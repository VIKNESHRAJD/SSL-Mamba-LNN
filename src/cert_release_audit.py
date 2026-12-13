"""Streaming CERT release audit. Python 3.10+, standard library only."""
import bz2
import csv
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

MODALITIES = {'logon', 'device', 'file', 'http', 'email'}


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    tmp.replace(path)


def verify_archive(path, checksum_path):
    expected = {}
    for line in Path(checksum_path).read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        expected[Path(name.strip().lstrip('*')).name] = digest.lower()
    path = Path(path)
    if path.name not in expected:
        raise ValueError(f'No SHA-256 entry for {path.name}')
    sha = hashlib.sha256()
    with path.open('rb') as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b''):
            sha.update(chunk)
    actual = sha.hexdigest()
    if actual != expected[path.name]:
        raise ValueError(f'SHA-256 mismatch: {path.name}')
    print(f'SHA-256 VERIFIED: {path.name}', flush=True)
    return actual


def parse_time(value):
    return datetime.strptime(value.strip(), '%m/%d/%Y %H:%M:%S').isoformat(sep=' ')


def audit_release(release, data_dir, report_dir, annotations, insiders):
    """annotations: records with release/modality/event_id/event_time/event_user.
    insiders: iterable of master-registry user IDs for this release.
    Outputs separate partial/final JSON; no final output on an exception.
    """
    csv.field_size_limit(10_000_000)
    data_dir, report_dir = Path(data_dir), Path(report_dir)
    path = data_dir / f'{release}.tar.bz2'
    final = report_dir / f'{release}_release_audit.json'
    partial = report_dir / f'{release}_release_audit_partial.json'
    # Invalidate old success when explicitly rerunning a release.
    if final.exists():
        raise FileExistsError(f'Completed report exists: {final}; load it or archive it before rerunning.')
    annotations = [dict(a) for a in annotations if a['release'] == release]
    known = set(insiders)
    targets = {(a['modality'], a['event_id']) for a in annotations}
    hits = {}
    accounts, roster = set(), set()
    seen = set()
    files = []
    state = {'release': release, 'scan_completed': False, 'files': files}
    try:
        state['sha256'] = verify_archive(path, data_dir / 'CHECKSUMS-sha256.txt')
        with bz2.BZ2File(path, 'rb') as decompressed:
            with tarfile.open(fileobj=decompressed, mode='r|', bufsize=1024*1024) as archive:
                for member in archive:
                    if not member.isfile():
                        continue
                    p = Path(member.name)
                    name = p.name.lower()
                    mod = p.stem.lower()
                    is_activity = name.endswith('.csv') and mod in MODALITIES
                    is_ldap = name.endswith('.csv') and 'ldap' in {x.lower() for x in p.parts[:-1]}
                    info = {'filename': member.name, 'size_bytes': member.size}
                    if not name.endswith('.csv'):
                        files.append(info)
                        continue
                    print('Processing:', member.name, flush=True)
                    with archive.extractfile(member) as stream:
                        # Decode BOM only on first line; no seekable() required.
                        first = stream.readline().decode('utf-8-sig')
                        def lines():
                            yield first
                            for line in stream:
                                yield line.decode('utf-8')
                        reader = csv.reader(lines(), strict=True)
                        header = [c.strip().lower() for c in next(reader, [])]
                        info['columns'] = header
                        if not (is_activity or is_ldap):
                            info['status'] = 'SCHEMA_ONLY'
                            files.append(info)
                            continue
                        required = {'user_id'} if is_ldap else {'id', 'date', 'user'}
                        if not required.issubset(header) or len(set(header)) != len(header):
                            info['status'] = 'UNSUPPORTED_SCHEMA'
                            files.append(info)
                            continue
                        if is_activity:
                            if mod in seen:
                                raise ValueError(f'Repeated activity file for {mod}')
                            seen.add(mod)
                            id_i, date_i, user_i = (header.index(x) for x in ('id','date','user'))
                        else:
                            user_i = header.index('user_id')
                        count = valid = malformed = 0
                        users = set()
                        for row in reader:
                            count += 1
                            if count % 2_000_000 == 0:
                                print(f'{mod}: {count:,} rows', flush=True)
                            if len(row) != len(header) or not row[user_i].strip():
                                malformed += 1
                                continue
                            user = row[user_i].strip()
                            if is_activity and (not row[id_i].strip() or not row[date_i].strip()):
                                malformed += 1
                                continue
                            valid += 1
                            users.add(user)
                            if is_activity:
                                key = (mod, row[id_i].strip())
                                if key in targets:
                                    if key in hits:
                                        hits[key]['count'] += 1
                                    else:
                                        try:
                                            stamp = parse_time(row[date_i])
                                        except ValueError:
                                            stamp = None
                                        hits[key] = {'count': 1, 'time': stamp, 'user': user}
                        (accounts if is_activity else roster).update(users)
                        info.update(status='SCANNED', modality=mod if is_activity else 'ldap', total_rows=count,
                                    structurally_valid_rows=valid, malformed_rows=malformed, unique_users=len(users))
                        files.append(info)
                        print(f'{count:,} rows; {malformed:,} malformed', flush=True)
                    save_json(partial, state)
        matches = []
        for a in annotations:
            key = (a['modality'], a['event_id'])
            hit = hits.get(key)
            if a['modality'] not in seen:
                status = 'MODALITY_NOT_AUDITED'
            elif hit is None:
                status = 'NOT_FOUND'
            elif hit['count'] != 1:
                status = 'AMBIGUOUS_RAW_KEY'
            elif hit['time'] == a['event_time'] and hit['user'] == a['event_user']:
                status = 'EXACT_MATCH'
            else:
                status = 'TIME_OR_ACCOUNT_MISMATCH'
            matches.append(dict(a, match_status=status, raw_key_matches=hit['count'] if hit else 0))
        exact_keys = {(a['modality'],a['event_id']) for a in matches if a['match_status']=='EXACT_MATCH'}
        state.update(scan_completed=True, modalities_scanned=sorted(seen),
                     modalities_not_scanned=sorted(MODALITIES-seen),
                     observed_accounts=sorted(accounts), ldap_users=sorted(roster),
                     annotated_insiders=sorted(known),
                     annotated_insiders_missing_from_logs=sorted(known-accounts),
                     annotated_insiders_missing_from_ldap=sorted(known-roster),
                     match_counts=dict(Counter(a['match_status'] for a in matches)),
                     unique_exact_event_keys=len(exact_keys), matches=matches)
        save_json(final, state)
        partial.unlink(missing_ok=True)
        print('SCAN FINISHED:', final, flush=True)
        return state
    except Exception as exc:
        state.update(scan_completed=False, error=f'{type(exc).__name__}: {exc}')
        save_json(partial, state)
        raise
