"""Streaming, fail-closed CERT inventory. Does not create training labels or splits."""
import argparse
import csv
import hashlib
import itertools
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

RELEASES = ('r1','r2','r3.1','r3.2','r4.1','r4.2','r5.1','r5.2','r6.1','r6.2')
EVENT_LOGS = {'logon','device','http','email','file'}
EVENT_FIELDS = ('release','user','scenario','modality','event_id','event_time','source')
COVERAGE_FIELDS = ('release','status','source','notes')
csv.field_size_limit(min(sys.maxsize, 2**31-1))


def sha256(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def timestamp(s):
    s = s.strip()
    for fmt in ('%m/%d/%Y %H:%M:%S','%m/%d/%Y %H:%M','%Y-%m-%d %H:%M:%S','%Y-%m-%dT%H:%M:%S'):
        try:
            return datetime.strptime(s, fmt).isoformat()
        except ValueError:
            pass
    raise ValueError(f'Unsupported timestamp: {s[:50]!r}')


def json_write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True)+'\n', encoding='utf-8')
    tmp.replace(path)


def csv_records(path, required):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as f:
        rd = csv.DictReader(f, strict=True)
        if not rd.fieldnames or not set(required) <= set(rd.fieldnames):
            raise ValueError(f'{path}: expected {required}')
        out = []
        for row in rd:
            if None in row or any(row[k] is None for k in required):
                raise ValueError(f'{path}: malformed row {rd.line_num}')
            out.append({k:row[k].strip() for k in required})
        return out


def registry(root):
    events = csv_records(root/'events.csv', EVENT_FIELDS)
    coverage_rows = csv_records(root/'coverage.csv', COVERAGE_FIELDS)
    coverage = {}
    for row in coverage_rows:
        r = row['release']
        if r not in RELEASES or r in coverage or row['status'] not in ('pending','complete','partial','unavailable'):
            raise ValueError(f'Invalid/duplicate coverage row: {r}')
        if row['status']=='complete' and not row['source']:
            raise ValueError(f'{r}: complete coverage needs source citation')
        coverage[r] = row
    targets = {}
    for row in events:
        if not all(row.values()) or row['release'] not in RELEASES or row['modality'] not in EVENT_LOGS:
            raise ValueError(f'Invalid event registry row: {row}')
        row['event_time'] = timestamp(row['event_time'])
        key = (row['release'],row['modality'],row['event_id'])
        if key in targets:
            raise ValueError(f'Duplicate event registry key: {key}')
        targets[key] = row
    return targets, coverage


def modality(path):
    return 'ldap' if any(p.lower()=='ldap' for p in path.parts) else path.stem.lower()


def inspect_csv(path, rel, root, targets, matches, users, mode_users, fingerprints=None):
    m = modality(path.relative_to(root))
    result = {'release':rel,'path':path.relative_to(root).as_posix(),'modality':m,
              'bytes':path.stat().st_size,'sha256':sha256(path),'rows':0,'bad_rows':0,
              'invalid_times':0,'missing_user':0,'missing_id':0,'min_time':None,'max_time':None,'status':'ok'}
    try:
        with path.open(encoding='utf-8-sig',newline='') as f:
            reader = csv.reader(f, strict=True)
            header = [h.strip().lower() for h in next(reader)]
            result['columns']=header
            if len(set(header))!=len(header) or not all(header):
                raise ValueError('duplicate/empty column names')
            lookup = {h:i for i,h in enumerate(header)}
            def col(*names):
                return next((lookup[n] for n in names if n in lookup), None)
            u, d, eid = col('user','user_id','userid'),col('date','timestamp','datetime'),col('id','event_id')
            if m in EVENT_LOGS and (u is None or d is None or eid is None):
                raise ValueError('unknown event schema; review and add explicit adapter')
            if m not in EVENT_LOGS:
                u = col('user','user_id','userid','employee_id')
            result['user_column'] = header[u] if u is not None else None
            for row in reader:
                result['rows'] += 1
                if len(row)!=len(header):
                    result['bad_rows']+=1
                    continue
                user = row[u].strip() if u is not None else ''
                if user:
                    mode_users[rel][m].add(user)
                    if m in EVENT_LOGS:
                        users[rel].add(user)
                if m not in EVENT_LOGS:
                    continue
                if not user: result['missing_user']+=1
                event_id = row[eid].strip()
                if not event_id: result['missing_id']+=1
                try:
                    t = timestamp(row[d])
                except ValueError:
                    result['invalid_times']+=1
                    continue
                if result['min_time'] is None or t<result['min_time']: result['min_time']=t
                if result['max_time'] is None or t>result['max_time']: result['max_time']=t
                if fingerprints is not None and user:
                    # Exact multiset of normalised event rows excluding user and event ID.
                    fields=sorted((header[i],v) for i,v in enumerate(row) if i not in (u,d,eid))
                    payload=json.dumps([m,t,fields],ensure_ascii=False,separators=(',',':')).encode()
                    digest=int.from_bytes(hashlib.sha256(payload).digest(),'big')
                    prev=fingerprints[rel].get(user,(0,0))
                    fingerprints[rel][user]=(prev[0]+1,(prev[1]+digest)%(2**256))
                key=(rel,m,event_id)
                if key in targets:
                    matches[key]['seen']+=1
                    expected=targets[key]
                    if user==expected['user'] and t==expected['event_time']:
                        matches[key]['exact']+=1
        if any(result[k] for k in ('bad_rows','invalid_times','missing_user','missing_id')):
            result['status']='review'
    except (UnicodeError,csv.Error,ValueError,StopIteration,OSError) as e:
        result['status']='error'; result['error']=str(e)
    return result


def run(root, answers, out, selected, fingerprint=False):
    targets, coverage = registry(answers)
    matches=defaultdict(Counter); users=defaultdict(set); mode_users=defaultdict(lambda:defaultdict(set))
    inventory=[]; summaries=[]; fingerprints=defaultdict(dict) if fingerprint else None
    for rel in selected:
        folder=root/rel
        paths=sorted(p for p in folder.rglob('*') if p.is_file() and p.suffix.lower()=='.csv') if folder.is_dir() else []
        files=[]
        for p in paths:
            print(f'Auditing {rel}/{p.relative_to(folder)}', flush=True)
            try:
                files.append(inspect_csv(p,rel,root,targets,matches,users,mode_users,fingerprints))
            except OSError as e:
                files.append({'release':rel,'path':str(p),'modality':modality(p.relative_to(folder)),'status':'error','error':str(e)})
        inventory.extend(files)
        keys=[k for k in targets if k[0]==rel]
        exact=[k for k in keys if matches[k]['seen']==matches[k]['exact']==1]
        unresolved=list(set(keys)-set(exact))
        malicious={targets[k]['user'] for k in exact}
        scenarios=Counter(targets[k]['scenario'] for k in exact)
        event_files=[f for f in files if f['modality'] in EVENT_LOGS]
        # Even complete coverage is a reviewer assertion, not automatic ground truth.
        ready=bool(event_files) and all(f['status']=='ok' for f in files) and coverage.get(rel,{}).get('status')=='complete' and not unresolved
        summaries.append({'release':rel,'csv_files':len(files),'event_files':len(event_files),
          'modalities_present':sorted({f['modality'] for f in files}),'observed_event_users':len(users[rel]),
          'users_per_modality':{m:len(v) for m,v in mode_users[rel].items()},
          'verified_malicious_users_lower_bound':len(malicious),'registry_events':len(keys),'matched_events':len(exact),
          'unmatched_or_ambiguous':len(unresolved),'verified_events_by_scenario':dict(scenarios),
          'coverage':coverage.get(rel,{}).get('status','pending'),
          'malicious_users_if_reviewed_complete':len(malicious) if ready else None,
          'other_observed_users_if_reviewed_complete':len(users[rel]-malicious) if ready else None,
          'status':'candidate_reviewed' if ready else 'blocked'})
    overlap=[]
    for a,b in itertools.combinations(selected,2):
        ua,ub=users[a],users[b]; common=ua&ub
        ha={f['sha256'] for f in inventory if f['release']==a and 'sha256' in f}
        hb={f['sha256'] for f in inventory if f['release']==b and 'sha256' in f}
        fa=set(fingerprints[a].values()) if fingerprint else set()
        fb=set(fingerprints[b].values()) if fingerprint else set()
        overlap.append({'exact_history_fingerprints_shared':len(fa&fb) if fingerprint else None,'a':a,'b':b,'common_user_ids':len(common),'jaccard':len(common)/len(ua|ub) if ua|ub else None,
                        'identical_file_hashes':sorted(ha&hb),'status':'candidate_overlap' if common or ha&hb or fa&fb else 'not_cleared'})
    report={'release_summaries':summaries,'files':inventory,'pairwise_overlap':overlap,
      'registry_match_issues':[{'release':k[0],'modality':k[1],'event_id':k[2],'seen':matches[k]['seen'],'exact':matches[k]['exact']} for k in targets if k[0] in selected and not matches[k]['seen']==matches[k]['exact']==1],
      'training_approved':False,'remaining_checks':['review archive completeness and all unrecognised modalities','verify answer-key coverage and onset semantics against original scenarios','audit shared generator lineage, event-level and near-duplicate histories','freeze partition policy after manual review']}
    json_write(out/'audit.json',report)
    print(json.dumps(summaries,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('data/raw')); p.add_argument('--answers',type=Path,default=Path('data/answers'))
    p.add_argument('--fingerprint',action='store_true',help='Hash normalised user histories (slow; exact only)')
    p.add_argument('--out',type=Path,default=Path('reports')); p.add_argument('--releases',nargs='+',choices=RELEASES,default=list(RELEASES))
    args=p.parse_args()
    try:
        report=run(args.raw,args.answers,args.out,list(dict.fromkeys(args.releases)),args.fingerprint)
    except (OSError,ValueError,csv.Error) as e:
        print(f'Audit failed: {e}',file=sys.stderr); return 2
    return 0 if all(s['status']=='candidate_reviewed' for s in report['release_summaries']) else 2

if __name__=='__main__':
    raise SystemExit(main())
