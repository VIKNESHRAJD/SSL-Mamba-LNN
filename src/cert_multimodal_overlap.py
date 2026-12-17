"""54G: bounded cross-release screening; no labels, raw IDs are audit-only."""
import json
import hashlib
import tempfile
import shutil
from pathlib import Path
from itertools import combinations

VERSION = '54G-overlap-v1'
ENGINE_REVISION = '54G-overlap-v1.2-batched'
EMPLOYEES_PER_BATCH = 32
PRIMARY = ('r4.2', 'r5.2', 'r6.2')
MODALITIES = ('device', 'file', 'email', 'http')
SAMPLE_MODULUS = 256
POLICY = dict(window_days=7, min_active_days=4, min_events=20,
              min_active_modalities=2, sample_modulus=SAMPLE_MODULUS,
              window_anchor='observed account-day; end within last observed activity day',
              coarse='relative day and four modality counts',
              fine='coarse plus first and last second of day per modality',
              sample='hash(event_id) modulo 256 equals zero; same DuckDB version',
              missing_day='no recorded events; not proven observation coverage')


def q(x):
    return "'" + str(x).replace("'", "''") + "'"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=2)); tmp.replace(path)


def parquet(path):
    return f'read_parquet({q(path)}, hive_partitioning=false)'


def connect():
    import duckdb
    c = duckdb.connect()
    c.execute("SET threads=1")
    c.execute("SET memory_limit='1GB'")
    c.execute("SET preserve_insertion_order=false")
    scratch = Path('/content/54g_duckdb') if Path('/content').exists() else Path(tempfile.gettempdir())/'54g_duckdb'
    scratch.mkdir(exist_ok=True)
    c.execute(f'SET temp_directory={q(scratch)}')
    return c


def copy_query(c, query, out):
    out = Path(out); out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.parquet.partial')
    if tmp.exists(): tmp.unlink()  # only this stage's own unfinished temporary output
    c.execute(f'COPY ({query}) TO {q(tmp)} (FORMAT PARQUET, COMPRESSION ZSTD)')
    out_tmp = parquet(tmp)
    rows = c.execute(f'SELECT count(*) FROM {out_tmp}').fetchone()[0]
    tmp.replace(out)
    return dict(path=str(out), rows=int(rows), bytes=out.stat().st_size, sha256=digest(out))


def cache(path, signature):
    if not Path(path).exists(): return None
    old = load(path)
    if old.get('status') != 'PASS' or old.get('signature') != signature: return None
    for out in old['outputs']:
        p = Path(out['path'])
        if not p.is_file() or p.stat().st_size != out['bytes'] or digest(p) != out['sha256']:
            return None
    return old


def daily_sql(source, modality):
    return f'''SELECT event_account AS account, CAST(event_time AS DATE) AS day,
      {q(modality)} AS modality, count(*)::BIGINT AS n,
      min(event_time) AS first_time, max(event_time) AS last_time
      FROM {parquet(source)} GROUP BY event_account, CAST(event_time AS DATE)'''


def sample_sql(source):
    return f'''SELECT event_id,event_time,event_account,pc,activity FROM {parquet(source)}
      WHERE hash(event_id) % {SAMPLE_MODULUS} = 0'''


def build_file(project, spec):
    import duckdb
    from cert_parquet_convert import output_paths, completed
    project = Path(project)
    r, m = spec['release'], spec['modality']
    if r not in PRIMARY or m not in MODALITIES or spec['legacy_email']:
        raise ValueError('Outside declared primary modern activity scope')
    source, source_ck = output_paths(project, spec)
    if not completed(project, spec, verify_hash=False): raise ValueError('Conversion checkpoint invalid')
    integrity_path = project/'checkpoints/phase2_integrity'/f'{r}_{m}.json'
    integ = load(integrity_path); conv = load(source_ck); stat = source.stat()
    sig = integ['signature']
    if not (integ['status']=='PASS' and integ['checksum_valid'] and integ['validated_rows']==spec['expected_rows']
            and sig['output_bytes']==stat.st_size and sig['output_mtime_ns']==stat.st_mtime_ns
            and sig['conversion_checkpoint_sha256']==digest(source_ck)
            and sig['expected_sha256']==conv['sha256'] and integ['sha256']==conv['sha256']):
        raise ValueError(f'Integrity evidence changed: {r}/{m}; review 54B')
    root = project/'data/processed/multimodal_overlap_v1'
    ck = project/'checkpoints/phase2_overlap'/f'{r}_{m}.json'
    signature = dict(version=VERSION, duckdb=duckdb.__version__, policy=POLICY,
                     source_sha256=conv['sha256'], integrity_sha256=digest(integrity_path), spec=spec)
    old = cache(ck, signature)
    if old is not None:
        print('[REUSED]',r,m,flush=True); return old
    print('[SCAN]',r,m,'daily aggregates',flush=True)
    c = connect()
    try:
        daily = copy_query(c, daily_sql(source,m), root/f'{r}_{m}_daily.parquet')
        observed = c.execute(f"SELECT coalesce(sum(n),0) FROM {parquet(daily['path'])}").fetchone()[0]
        if observed != spec['expected_rows']: raise ValueError('Daily aggregation row coverage mismatch')
        print('[SCAN]',r,m,'deterministic ID sample',flush=True)
        sample = copy_query(c, sample_sql(source), root/f'{r}_{m}_sample.parquet')
    finally: c.close()
    result = dict(status='PASS',release=r,modality=m,source_rows=int(observed),
                  daily_rows=daily['rows'],sample_rows=sample['rows'],signature=signature,outputs=[daily,sample])
    save(ck,result); print('[PASS]',r,m,result['source_rows'],flush=True); return result


def profile_sql(daily_paths, mapping, release):
    union = ' UNION ALL '.join(f'SELECT * FROM {parquet(p)}' for p in daily_paths)
    fields=[]; counts=[]; fine=[]
    for m in MODALITIES:
        fields += [f"coalesce(sum(n) FILTER (WHERE modality={q(m)}),0)::BIGINT AS {m}_n",
                   f"coalesce(min(first_sec) FILTER (WHERE modality={q(m)}),-1) AS {m}_lo",
                   f"coalesce(max(last_sec) FILTER (WHERE modality={q(m)}),-1) AS {m}_hi"]
        counts.append(f'{m}_n'); fine.extend([f'{m}_n',f'{m}_lo',f'{m}_hi'])
    tokens=lambda cols: 'concat_ws(\',\',' + ','.join(f'CAST({x} AS VARCHAR)' for x in cols)+')'
    sum_mods = '+'.join(f'CASE WHEN sum(b.{m}_n)>0 THEN 1 ELSE 0 END' for m in MODALITIES)
    return f'''WITH raw AS ({union}), mapped AS (
      SELECT m.employee_key, d.day,d.modality,d.n,
        date_diff('second', CAST(d.day AS TIMESTAMP),d.first_time) AS first_sec,
        date_diff('second', CAST(d.day AS TIMESTAMP),d.last_time) AS last_sec
      FROM raw d JOIN {parquet(mapping)} m ON d.account=m.event_account AND m.release={q(release)}
      WHERE m.employee_key IS NOT NULL
    ), daily AS (
      SELECT employee_key,day,{','.join(fields)} FROM mapped GROUP BY employee_key,day
    ), tokens AS (
      SELECT *, {tokens(counts)} AS coarse_token,{tokens(fine)} AS fine_token,
        {'+'.join(counts)} AS day_events FROM daily
    ), bounds AS (SELECT employee_key,max(day) AS last_day FROM daily GROUP BY employee_key)
    SELECT a.employee_key,a.day AS anchor_day,count(*)::BIGINT AS active_days,
      sum(b.day_events)::BIGINT AS total_events,
      sha256(string_agg(CAST(date_diff('day',a.day,b.day) AS VARCHAR)||':'||b.coarse_token,'|' ORDER BY b.day)) AS coarse_hash,
      sha256(string_agg(CAST(date_diff('day',a.day,b.day) AS VARCHAR)||':'||b.fine_token,'|' ORDER BY b.day)) AS fine_hash
    FROM tokens a JOIN bounds z ON a.employee_key=z.employee_key
    CROSS JOIN range(7) AS offsets(day_offset)
    JOIN tokens b ON a.employee_key=b.employee_key AND b.day=a.day+CAST(offsets.day_offset AS INTEGER)
    WHERE a.day+6 <= z.last_day
    GROUP BY a.employee_key,a.day HAVING count(*)>=4 AND sum(b.day_events)>=20 AND ({sum_mods})>=2'''


def build_profile_batched(c, paths, mapping, release, project, signature,
                          batch_size=None):
    """Compute identical windows in disjoint employee groups; persist each group."""
    if batch_size is None:
        batch_size = EMPLOYEES_PER_BATCH
    if batch_size < 1:
        raise ValueError('batch_size must be positive')
    project = Path(project)
    root = project/'data/processed/multimodal_overlap_v1'
    shard_root = root/'weekly_batches'/release
    shard_ck = project/'checkpoints/phase2_overlap/weekly_batches'/release
    shard_root.mkdir(parents=True, exist_ok=True)
    shard_ck.mkdir(parents=True, exist_ok=True)
    keys = [r[0] for r in c.execute(f"""SELECT DISTINCT employee_key
        FROM {parquet(mapping)} WHERE release={q(release)}
        AND employee_key IS NOT NULL ORDER BY employee_key""").fetchall()]
    if not keys:
        raise ValueError('No mapped employees for '+release)
    # Batch layout is a cache key, not a research policy change.
    groups = [keys[i:i+batch_size] for i in range(0,len(keys),batch_size)]
    outputs = []
    scratch = Path('/content') if Path('/content').is_dir() else Path(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(prefix='54g_weekly_',dir=scratch) as temp:
        temp = Path(temp)
        # Copy compact daily inputs only, never the original activity files.
        total_bytes = sum(Path(p).stat().st_size for p in paths)
        local_paths = paths
        if shutil.disk_usage(temp).free > total_bytes + 2*1024**3:
            local_paths = []
            print('[STAGE] Compact daily inputs to local disk',release,flush=True)
            for i,p in enumerate(paths):
                dst = temp/f'daily_{i}.parquet'
                shutil.copyfile(p,dst)
                if digest(dst) != digest(p):
                    raise ValueError('Local daily copy checksum mismatch')
                local_paths.append(dst)
        else:
            print('[STAGE] Using Drive daily files (limited local disk)',release,flush=True)
        for i,group in enumerate(groups):
            name = f'b{batch_size:04d}_{i:05d}'
            cp = shard_ck/f'{name}.json'
            batch_sig = dict(profile_signature=signature, batch_revision=ENGINE_REVISION,
                             batch_size=batch_size, employee_keys_sha256=hashlib.sha256(
                                 json.dumps(group,ensure_ascii=False).encode()).hexdigest())
            prev = cache(cp,batch_sig)
            if prev is not None:
                print(f'[REUSED] {release} weekly batch {i+1}/{len(groups)}',flush=True)
                outputs.append(prev['outputs'][0]); continue
            print(f'[BUILD] {release} weekly batch {i+1}/{len(groups)} ({len(group)} employees)',flush=True)
            # Include all aliases mapping to each employee; no employee crosses batches.
            batch_map = temp/'mapping.parquet'
            in_list = ','.join(q(k) for k in group)
            copy_query(c,f"""SELECT * FROM {parquet(mapping)} WHERE release={q(release)}
                      AND employee_key IN ({in_list})""",batch_map)
            out = copy_query(c,profile_sql(local_paths,batch_map,release),shard_root/f'{name}.parquet')
            actual = {r[0] for r in c.execute(f"SELECT DISTINCT employee_key FROM {parquet(out['path'])}").fetchall()}
            if not actual.issubset(set(group)):
                raise ValueError('Batch contains unexpected employee')
            duplicates = c.execute(f"""SELECT count(*) FROM (SELECT employee_key,anchor_day
              FROM {parquet(out['path'])} GROUP BY employee_key,anchor_day HAVING count(*)>1)""").fetchone()[0]
            if duplicates:
                raise ValueError('Duplicate employee-day windows in batch')
            save(cp,dict(status='PASS',signature=batch_sig,outputs=[out]))
            outputs.append(out)
            print(f"[PASS] {release} batch {i+1}/{len(groups)}: {out['rows']:,} windows",flush=True)
    # Explicit file list: ignore any abandoned shards from other batch layouts.
    inputs = '['+','.join(q(o['path']) for o in outputs)+']'
    out = copy_query(c,f'SELECT * FROM read_parquet({inputs}, hive_partitioning=false)',root/f'{release}_weekly.parquet')
    if out['rows'] != sum(o['rows'] for o in outputs):
        raise ValueError('Combined weekly row count mismatch')
    return out


def build_profile(project, release, results):
    import duckdb
    project=Path(project)
    results=sorted(results,key=lambda x:x['modality'])
    if {x['modality'] for x in results}!=set(MODALITIES) or len(results)!=4 or any(x['release']!=release for x in results):
        raise ValueError('Incomplete modality inputs')
    mapping=project/'data/processed/identity_v1/activity_account_mapping.parquet'
    identity=load(project/'checkpoints/phase2_identity_checkpoint.json')
    if digest(mapping)!=identity['account_mapping_sha256']: raise ValueError('Identity mapping changed')
    signature=dict(version=VERSION,policy=POLICY,duckdb=duckdb.__version__, mapping_sha256=digest(mapping),
                   daily_hashes=[x['outputs'][0]['sha256'] for x in results])
    ck=project/'checkpoints/phase2_overlap'/f'{release}_profile.json'
    old=cache(ck,signature)
    if old is not None: print('[REUSED] profile',release,flush=True); return old
    paths=[x['outputs'][0]['path'] for x in results]
    union=' UNION ALL '.join(f'SELECT * FROM {parquet(p)}' for p in paths)
    c=connect()
    try:
        if c.execute(f'''SELECT count(*) FROM (SELECT event_account FROM {parquet(mapping)}
            WHERE release={q(release)} GROUP BY event_account HAVING count(*)>1)''').fetchone()[0]:
            raise ValueError('Duplicate identity mapping')
        counts=c.execute(f'''SELECT sum(d.n),coalesce(sum(d.n) FILTER (WHERE m.employee_key IS NOT NULL),0),
             count(DISTINCT m.employee_key) FROM ({union}) d LEFT JOIN {parquet(mapping)} m
             ON d.account=m.event_account AND m.release={q(release)}''').fetchone()
        if counts[0]!=sum(x['source_rows'] for x in results): raise ValueError('Profile coverage mismatch')
        print('[BUILD] weekly profile',release,flush=True)
        out=build_profile_batched(c,paths,mapping,release,project,signature)
        covered=c.execute(f"SELECT count(DISTINCT employee_key) FROM {parquet(out['path'])}").fetchone()[0]
    finally: c.close()
    result=dict(status='PASS',release=release,source_rows=int(counts[0]),mapped_rows=int(counts[1]),
                unresolved_rows=int(counts[0]-counts[1]),mapped_employees=int(counts[2]),
                eligible_windows=out['rows'],covered_employees=int(covered),signature=signature,outputs=[out])
    save(ck,result); return result


def compare_samples(c, a, b):
    pa,pb=parquet(a),parquet(b)
    fields='event_id,event_time,event_account,pc,activity'
    def shared(cols):
        return int(c.execute(f'SELECT count(*) FROM (SELECT {cols} FROM {pa} INTERSECT SELECT {cols} FROM {pb})').fetchone()[0])
    return dict(shared_sampled_event_ids=shared('event_id'),shared_projected_records=shared(fields))


def compare_profiles(c,a,b,kind):
    if kind not in ('coarse','fine'): raise ValueError(kind)
    col=kind+'_hash'; pa,pb=parquet(a),parquet(b)
    shared=c.execute(f'SELECT count(*) FROM (SELECT {col} FROM {pa} INTERSECT SELECT {col} FROM {pb})').fetchone()[0]
    result={'shared_signatures':int(shared)}; flags=[]
    for side,x,y in [('a',pa,pb),('b',pb,pa)]:
        matched=f'SELECT x.employee_key FROM {x} x WHERE EXISTS (SELECT 1 FROM {y} y WHERE x.{col}=y.{col})'
        n,u=c.execute(f'SELECT count(*),count(DISTINCT employee_key) FROM ({matched})').fetchone()
        result[f'matching_windows_{side}']=int(n); result[f'affected_employees_{side}']=int(u)
        flags.extend((side,z[0]) for z in c.execute(f'SELECT DISTINCT employee_key FROM ({matched})').fetchall())
    return result,flags


def self_test():
    """End-to-end small DuckDB/Parquet SQL test; no real dataset access."""
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp); c=connect()
        try:
            daily=[]
            for m in MODALITIES:
                raw=root/f'{m}_raw.parquet'
                copy_query(c,"""SELECT 'ID'||CAST(i AS VARCHAR) AS event_id,
                  TIMESTAMP '2010-01-01 08:00:00'+i*INTERVAL '1 day' AS event_time,
                  'TEST001' AS event_account,'PC1' AS pc,'action' AS activity
                  FROM range(8) t(i) CROSS JOIN range(3) repeats(j)""",raw)
                d=root/f'{m}_daily.parquet'; info=copy_query(c,daily_sql(raw,m),d); assert info['rows']==8
                assert c.execute(f'SELECT sum(n) FROM {parquet(d)}').fetchone()[0]==24
                daily.append(d)
            mapping=root/'mapping.parquet'
            copy_query(c,"SELECT 'r4.2' AS release,'TEST001' AS event_account,'r4.2::TEST001' AS employee_key",mapping)
            p=root/'weekly.parquet'; info=copy_query(c,profile_sql(daily,mapping,'r4.2'),p)
            assert info['rows']==2
            x,flags=compare_profiles(c,p,p,'fine')
            assert x['shared_signatures']==1 and x['matching_windows_a']==2 and len(flags)==2
            s=root/'sample.parquet'; copy_query(c,sample_sql(raw),s)
            exact=compare_samples(c,raw,raw)
            assert exact=={'shared_sampled_event_ids':8,'shared_projected_records':8}
        finally: c.close()
    return True


def batch_self_test():
    """Compare the original range join and batched equality join, including cache reuse."""
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp); c=connect()
        try:
            paths=[]
            for m in MODALITIES:
                d=root/f'{m}_daily.parquet'
                copy_query(c,f"""SELECT account,DATE '2010-12-27'+CAST(i AS INTEGER) AS day,
                  {q(m)} AS modality, (i+3)::BIGINT AS n,
                  TIMESTAMP '2010-12-27 08:00:01'+i*INTERVAL '1 day' AS first_time,
                  TIMESTAMP '2010-12-27 19:00:02'+i*INTERVAL '1 day' AS last_time
                  FROM range(15) t(i) CROSS JOIN (VALUES ('A'),('ALIAS_A'),('B'),('C'),('UNKNOWN')) a(account)
                  WHERE (account!='B' OR i%3!=0) AND (account!='C' OR i<3)""",d)
                paths.append(d)
            mapping=root/'mapping.parquet'
            copy_query(c,"""SELECT 'r4.2' AS release, account AS event_account, employee_key
              FROM (VALUES ('A','r4.2::A'),('ALIAS_A','r4.2::A'),('B','r4.2::B'),('C','r4.2::C')) m(account,employee_key)""",mapping)
            old_sql=profile_sql(paths,mapping,'r4.2').replace(
                "CROSS JOIN range(7) AS offsets(day_offset)\n    JOIN tokens b ON a.employee_key=b.employee_key AND b.day=a.day+CAST(offsets.day_offset AS INTEGER)",
                'JOIN tokens b ON a.employee_key=b.employee_key AND b.day BETWEEN a.day AND a.day+6')
            ref=copy_query(c,old_sql,root/'reference.parquet')
            signature={'synthetic':True}
            out=build_profile_batched(c,paths,mapping,'r4.2',root,signature,batch_size=1)
            assert ref['rows']==out['rows'] and out['rows']>0
            for a,b in [(ref,out),(out,ref)]:
                assert c.execute(f"SELECT count(*) FROM (SELECT * FROM {parquet(a['path'])} EXCEPT ALL SELECT * FROM {parquet(b['path'])})").fetchone()[0]==0
            reused=build_profile_batched(c,paths,mapping,'r4.2',root,signature,batch_size=1)
            assert reused['rows']==out['rows']
        finally:
            c.close()
    return True
