"""Cell 54E: conservative, retrospective sender identity candidates; no label promotion."""
import json
import re
from collections import Counter, defaultdict
from datetime import date, datetime, timezone
from pathlib import Path

VERSION = '54E-email-v1'
RELEASES = {'r2': 1189372, 'r3.1': 1994071, 'r3.2': 1975101}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def normalized_address(value):
    if not isinstance(value, str):
        return None
    address = value.strip().casefold()
    # Bare single address only; no guessing display names or multi-address fields.
    return address if re.fullmatch(r'[^\s@<>,;]+@[^\s@<>,;]+', address) else None


def previous_month(stamp):
    y, m = stamp.year, stamp.month
    return f'{y-1:04d}-12' if m == 1 else f'{y:04d}-{m-1:02d}'


def build_index(rows, release, valid_users):
    by_month = defaultdict(lambda: defaultdict(set))
    for row in rows:
        require(row['release'] == release, 'Mixed LDAP releases')
        uid = row['user_id']
        require(uid in valid_users, 'LDAP account not in canonical registry')
        month = row['snapshot_month']
        first = date.fromisoformat(month + '-01')
        require(row['snapshot_period_start'] == first, 'LDAP month mismatch')
        following = date(first.year + (first.month == 12), first.month % 12 + 1, 1)
        require(row['candidate_available_from'] == following, 'LDAP candidate availability mismatch')
        by_month[month]  # Preserve months with no usable addresses.
        addr = normalized_address(row['email_normalized'])
        if addr:
            by_month[month][addr].add(uid)
    # Store cumulative ownership conflicts at each observed month, never use future snapshots.
    history = defaultdict(set)
    conflicts = {}
    for month, mapping in sorted(by_month.items()):
        for addr, users in mapping.items():
            history[addr].update(users)
        conflicts[month] = {addr for addr, owners in history.items() if len(owners) > 1}
    return by_month, conflicts


def resolve_sender(sender, stamp, index):
    addr = normalized_address(sender)
    month = previous_month(stamp)
    by_month, conflicts = index
    if addr is None:
        return None, None, 'INVALID_OR_MISSING_SENDER'
    if month not in by_month:
        return None, None, 'NO_PRIOR_MONTH_SNAPSHOT'
    owners = by_month[month].get(addr, set())
    if not owners:
        return None, month, 'NO_PRIOR_MONTH_ADDRESS_MATCH'
    if len(owners) != 1:
        return None, month, 'AMBIGUOUS_PRIOR_MONTH_ADDRESS'
    if addr in conflicts[month]:
        return None, month, 'HISTORICAL_ADDRESS_CONFLICT'
    return next(iter(owners)), month, 'CANDIDATE_PRIOR_MONTH'


def schema():
    import pyarrow as pa
    return pa.schema([
        pa.field('release', pa.string(), False),
        pa.field('source_file', pa.string(), False),
        pa.field('source_record', pa.int64(), False),
        pa.field('event_id', pa.string(), False),
        pa.field('event_time', pa.timestamp('us'), False),
        pa.field('candidate_user_id', pa.string()),
        pa.field('candidate_employee_key', pa.string()),
        pa.field('evidence_snapshot_month', pa.string()),
        pa.field('attribution_status', pa.string(), False),
        pa.field('actor_verified', pa.bool_(), False),
        pa.field('training_eligible', pa.bool_(), False),
    ])


def paths(project, release):
    p = Path(project)
    return (p/'data/processed/legacy_email_attribution_v1'/f'{release}_email_attribution.parquet',
            p/'checkpoints/phase2_legacy_email'/f'{release}.json')


def inputs(project, data_dir, plan, release):
    from cert_parquet_convert import completed, output_paths, sha256_file
    from cert_ldap_extract import saved_result as saved_ldap
    import pyarrow.parquet as pq
    project = Path(project)
    require(release in RELEASES, 'Unsupported legacy email release')
    specs = [s for s in plan if s['release'] == release and s['modality'] == 'email']
    require(len(specs) == 1, 'Expected one legacy email source')
    spec = specs[0]
    require(spec['legacy_email'] and spec['expected_rows'] == RELEASES[release], 'Unexpected legacy source inventory')
    require(completed(project, spec, verify_hash=False), 'Conversion checkpoint invalid')
    source, conv_cp = output_paths(project, spec)
    conv = read_json(conv_cp)
    integrity_cp = project/'checkpoints/phase2_integrity'/f'{release}_email.json'
    integrity = read_json(integrity_cp)
    stat = source.stat()
    sig = integrity['signature']
    require(integrity['status'] == 'PASS' and integrity['checksum_valid'] is True and integrity['schema_valid'] is True and integrity['validated_rows'] == spec['expected_rows'], '54B source integrity incomplete')
    require(sig['output_bytes'] == stat.st_size and sig['output_mtime_ns'] == stat.st_mtime_ns and sig['conversion_checkpoint_sha256'] == sha256_file(conv_cp) and sig['expected_sha256'] == conv['sha256'] and integrity['sha256'] == conv['sha256'], '54B source signature changed')
    ldap = saved_ldap(project, data_dir, plan, release)
    require(ldap is not None, 'LDAP checkpoint invalid')
    identity_cp = read_json(project/'checkpoints/phase2_identity_checkpoint.json')
    require(identity_cp['status'] in ('IDENTITY_MAPPING_PASSED', 'IDENTITY_MAPPING_PASSED_WITH_LIMITATIONS'), '54D incomplete')
    registry = project/'data/processed/identity_v1/canonical_employee_registry.parquet'
    registry_hash = sha256_file(registry)
    require(registry_hash == identity_cp['employee_registry_sha256'], 'Canonical registry changed')
    signature = dict(version=VERSION, source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns,
                     source_sha256=conv['sha256'], integrity_checkpoint_sha256=sha256_file(integrity_cp),
                     ldap_sha256=ldap['output_sha256'], registry_sha256=registry_hash, expected_rows=spec['expected_rows'])
    return spec, source, Path(ldap['output_path']), registry, signature


def saved_result(project, data_dir, plan, release):
    import pyarrow.parquet as pq
    from cert_parquet_convert import sha256_file
    out, cp = paths(project, release)
    if not out.is_file() or not cp.is_file():
        return None
    spec, source, ldap, registry, sig = inputs(project, data_dir, plan, release)
    result = read_json(cp)
    if (result.get('status') != 'PASS' or result.get('signature') != sig or
        result.get('rows') != spec['expected_rows'] or result.get('output_sha256') != sha256_file(out) or
        sum(result.get('status_counts', {}).values()) != spec['expected_rows'] or
        result.get('candidate_rows') != result.get('status_counts', {}).get('CANDIDATE_PRIOR_MONTH', 0)):
        return None
    with pq.ParquetFile(out) as pf:
        if pf.metadata.num_rows != result['rows'] or not pf.schema_arrow.equals(schema(), check_metadata=False):
            return None
    return result


def convert_release(project, data_dir, plan, release, batch_size=8192):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from cert_parquet_convert import sha256_file, write_json
    previous = saved_result(project, data_dir, plan, release)
    if previous is not None:
        print('[REUSED]', release, previous['rows'], flush=True)
        return previous
    spec, source, ldap, registry, sig = inputs(project, data_dir, plan, release)
    users = {r['canonical_user_id'] for r in pq.read_table(registry, columns=['release','canonical_user_id']).to_pylist() if r['release'] == release}
    index = build_index(pq.read_table(ldap, columns=['release','user_id','snapshot_month','snapshot_period_start','candidate_available_from','email_normalized']).to_pylist(), release, users)
    out, cp = paths(project, release)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.parquet.partial')
    counts = Counter()
    n = 0
    next_progress = 250000
    cols = ['release','source_file','source_record','event_id','event_time','event_account','pc','payload_json']
    with pq.ParquetFile(source) as pf, pq.ParquetWriter(tmp, schema(), compression='zstd') as writer:
        for batch in pf.iter_batches(batch_size=batch_size, columns=cols, use_threads=True):
            records = []
            for row in batch.to_pylist():
                n += 1
                require(row['release'] == release and row['source_file'] == spec['member'] and row['source_record'] == n, f'Source key mismatch at {n}')
                require(row['event_account'] is None and row['pc'] is None, f'Unexpected recorded account/PC at {n}')
                payload = json.loads(row['payload_json'])
                require(isinstance(payload, dict) and 'from' in payload, f'Missing sender field at {n}')
                uid, month, status = resolve_sender(payload['from'], row['event_time'], index)
                counts[status] += 1
                records.append(dict(release=release,source_file=row['source_file'],source_record=n,event_id=row['event_id'],event_time=row['event_time'],candidate_user_id=uid,candidate_employee_key=f'{release}::{uid}' if uid else None,evidence_snapshot_month=month,attribution_status=status,actor_verified=False,training_eligible=False))
            writer.write_table(pa.Table.from_pylist(records, schema=schema()))
            if n >= next_progress:
                print(f'{release}: {n:,}/{spec["expected_rows"]:,}', flush=True)
                next_progress = (n//250000+1)*250000
    require(n == spec['expected_rows'] and sum(counts.values()) == n, 'Incomplete attribution scan')
    with pq.ParquetFile(tmp) as pf:
        require(pf.metadata.num_rows == n and pf.schema_arrow.equals(schema(),check_metadata=False),'Sidecar schema/count failure')
    require(inputs(project,data_dir,plan,release)[-1] == sig, 'Inputs changed during scan')
    digest = sha256_file(tmp)
    tmp.replace(out)
    require(sha256_file(out) == digest,'Sidecar checksum failure')
    candidate_rows = counts['CANDIDATE_PRIOR_MONTH']
    result = dict(version=VERSION,release=release,status='PASS',rows=n,candidate_rows=candidate_rows,
                  unresolved_rows=n-candidate_rows,verified_actor_rows=0,training_eligible_rows=0,
                  status_counts=dict(counts),signature=sig,output_path=str(out),output_sha256=digest,
                  validated_at=datetime.now(timezone.utc).isoformat())
    write_json(cp,result)
    print('[PASS]',release,'rows:',n,'candidates:',candidate_rows,flush=True)
    return result


def self_test():
    def row(month, uid, addr):
        start = date.fromisoformat(month+'-01')
        end = date(start.year+(start.month==12),start.month%12+1,1)
        return dict(release='r2',snapshot_month=month,snapshot_period_start=start,candidate_available_from=end,user_id=uid,email_normalized=addr)
    idx = build_index([row('2010-01','U1','a@test.example'),row('2010-02','U2','a@test.example'),row('2010-02','U1','b@test.example'),row('2010-02','U2','b@test.example'),row('2010-02','U2','c@test.example')],'r2',{'U1','U2'})
    tests = [
        (resolve_sender(' A@Test.Example ',datetime(2010,2,1),idx),('U1','2010-01','CANDIDATE_PRIOR_MONTH')),
        (resolve_sender('a@test.example',datetime(2010,3,1),idx),(None,'2010-02','HISTORICAL_ADDRESS_CONFLICT')),
        (resolve_sender('b@test.example',datetime(2010,3,1),idx),(None,'2010-02','AMBIGUOUS_PRIOR_MONTH_ADDRESS')),
        (resolve_sender('c@test.example',datetime(2010,2,1),idx),(None,'2010-01','NO_PRIOR_MONTH_ADDRESS_MATCH')),
        (resolve_sender('a@test.example',datetime(2010,1,1),idx),(None,None,'NO_PRIOR_MONTH_SNAPSHOT')),
        (resolve_sender('a@test.example',datetime(2010,4,1),idx),(None,None,'NO_PRIOR_MONTH_SNAPSHOT')),
        (resolve_sender('a@test.example;b@test.example',datetime(2010,2,1),idx),(None,None,'INVALID_OR_MISSING_SENDER')),
        (resolve_sender(None,datetime(2010,2,1),idx),(None,None,'INVALID_OR_MISSING_SENDER')),
        (resolve_sender('c@test.example',datetime(2010,3,1),idx),('U2','2010-02','CANDIDATE_PRIOR_MONTH')),
        (previous_month(datetime(2011,1,1)),'2010-12'),
    ]
    for actual, expected in tests:
        require(actual == expected, f'Synthetic test failed: {actual} != {expected}')
    return len(tests)
