"""Cell 54C: extract audited monthly CERT LDAP snapshots (private data)."""
import bz2
import csv
import hashlib
import json
import re
import tarfile
from datetime import date, datetime, timezone
from pathlib import Path, PurePosixPath

VERSION = '54C-ldap-v1'
ATTRS = ('email', 'role', 'projects', 'business_unit', 'functional_unit', 'department', 'team', 'supervisor')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def period(member):
    stem = PurePosixPath(member).stem
    require(re.fullmatch(r'\d{4}-\d{2}', stem) is not None,
            f'Unrecognised LDAP snapshot month: {member}')
    year, month = map(int, stem.split('-'))
    start = date(year, month, 1)
    end = date(year + (month == 12), 1 if month == 12 else month + 1, 1)
    return start, end


def ldap_inventory(project, release):
    report = Path(project)/'reports'/f'{release}_release_audit.json'
    audit = read_json(report)
    require(audit['scan_completed'] is True and audit['release'] == release,
            f'Phase 1 audit incomplete: {release}')
    entries = []
    for f in audit['files']:
        name = PurePosixPath(f['filename'])
        if name.suffix.lower() != '.csv' or 'ldap' not in {x.lower() for x in name.parts[:-1]}:
            continue
        require(f.get('status') == 'SCANNED', f'Unsupported LDAP schema: {name}')
        require(int(f['malformed_rows']) == 0, f'Malformed LDAP rows require review: {name}')
        header = f['columns']
        require('user_id' in header and len(set(header)) == len(header), f'Invalid LDAP header: {name}')
        start, end = period(str(name))
        entries.append(dict(member=f['filename'], size_bytes=int(f['size_bytes']),
                            header=header, expected_rows=int(f['total_rows']),
                            expected_unique_users=int(f['unique_users']),
                            snapshot_month=start.isoformat()[:7],
                            candidate_available_from=end.isoformat()))
    require(len({e['member'] for e in entries}) == len(entries), f'Duplicate LDAP member: {release}')
    require(len({e['snapshot_month'] for e in entries}) == len(entries), f'Duplicate LDAP month: {release}')
    return entries


def parse_snapshot(stream, spec, release):
    csv.field_size_limit(10_000_000)
    first = stream.readline().decode('utf-8-sig')
    def lines():
        yield first
        for line in stream:
            yield line.decode('utf-8')
    reader = csv.reader(lines(), strict=True)
    header = [c.strip().lower() for c in next(reader, [])]
    require(header == spec['header'], f'LDAP header changed: {spec["member"]}')
    start, end = period(spec['member'])
    rows = []
    users = set()
    for i, row in enumerate(reader, 1):
        require(len(row) == len(header), f'LDAP row width mismatch: {spec["member"]}:{i}')
        values = dict(zip(header, row))
        uid = values['user_id'].strip()
        require(bool(uid), f'Empty LDAP user: {spec["member"]}:{i}')
        users.add(uid)
        record = dict(release=release, snapshot_month=start.isoformat()[:7],
                      snapshot_period_start=start, snapshot_period_end_exclusive=end,
                      candidate_available_from=end, effective_date_verified=False,
                      source_file=spec['member'], source_record=i,
                      user_id_raw=values['user_id'], user_id=uid)
        record.update({k: (values.get(k, '').strip() or None) for k in ATTRS})
        record['email_normalized'] = record['email'].casefold() if record['email'] else None
        rows.append(record)
    require(len(rows) == spec['expected_rows'], f'LDAP row count mismatch: {spec["member"]}')
    require(len(users) == spec['expected_unique_users'], f'LDAP unique user mismatch: {spec["member"]}')
    return rows, users


def iter_snapshots(archive_path, entries, release):
    """Read just audited LDAP members; stop when the inventory is satisfied."""
    pending = {e['member']: e for e in entries}
    if not pending:
        return
    with bz2.BZ2File(archive_path, 'rb') as raw:
        with tarfile.open(fileobj=raw, mode='r|', bufsize=1024*1024) as archive:
            for member in archive:
                if member.name not in pending:
                    continue
                spec = pending.pop(member.name)
                require(member.isfile() and member.size == spec['size_bytes'], f'LDAP member changed: {member.name}')
                with archive.extractfile(member) as stream:
                    rows, users = parse_snapshot(stream, spec, release)
                yield spec, rows, users
                if not pending:
                    break
    require(not pending, f'Missing audited LDAP members: {sorted(pending)}')


def schema():
    import pyarrow as pa
    return pa.schema([pa.field('release',pa.string(),False),pa.field('snapshot_month',pa.string(),False),
        pa.field('snapshot_period_start',pa.date32(),False),pa.field('snapshot_period_end_exclusive',pa.date32(),False),
        pa.field('candidate_available_from',pa.date32(),False),pa.field('effective_date_verified',pa.bool_(),False),
        pa.field('source_file',pa.string(),False),pa.field('source_record',pa.int64(),False),
        pa.field('user_id_raw',pa.string(),False),pa.field('user_id',pa.string(),False),
        *[pa.field(k,pa.string()) for k in ATTRS],pa.field('email_normalized',pa.string())])


def paths(project, release):
    p = Path(project)
    return (p/'data'/'processed'/'ldap_v1'/f'{release}_ldap.parquet',
            p/'checkpoints'/'phase2_ldap'/f'{release}.json')


def signature(project, data_dir, plan, release):
    project, data_dir = Path(project), Path(data_dir)
    audit_path = project/'reports'/f'{release}_release_audit.json'
    audit = read_json(audit_path)
    archive = data_dir/f'{release}.tar.bz2'
    stat = archive.stat()
    specs = [s for s in plan if s['release'] == release]
    require(bool(specs), f'No conversion plan for {release}')
    for s in specs:
        require(stat.st_size == s['archive_size'] and stat.st_mtime_ns == s['archive_mtime_ns'],
                f'Archive metadata changed: {release}')
        require(audit['sha256'] == s['phase1_archive_sha256'], f'Phase 1 source hash differs: {release}')
    return dict(version=VERSION,archive_bytes=stat.st_size,archive_mtime_ns=stat.st_mtime_ns,
                recorded_source_sha256=audit['sha256'],audit_sha256=sha256_file(audit_path))


def saved_result(project, data_dir, plan, release):
    import pyarrow.parquet as pq
    out, cp = paths(project,release)
    if not cp.is_file() or not out.is_file():
        return None
    result = read_json(cp)
    entries = ldap_inventory(project,release)
    if (result.get('status') != 'PASS' or result.get('signature') != signature(project,data_dir,plan,release)
        or result.get('snapshots') != len(entries) or result.get('rows') != sum(e['expected_rows'] for e in entries)
        or result.get('output_sha256') != sha256_file(out)):
        return None
    with pq.ParquetFile(out) as f:
        if f.metadata.num_rows != result['rows'] or not f.schema_arrow.equals(schema(),check_metadata=False):
            return None
    return result


def convert_ldap_release(project, data_dir, plan, release):
    import pyarrow as pa
    import pyarrow.parquet as pq
    project, data_dir = Path(project), Path(data_dir)
    sig = signature(project,data_dir,plan,release)
    entries = ldap_inventory(project,release)
    previous = saved_result(project,data_dir,plan,release)
    if previous is not None:
        print('[REUSED]',release,previous['rows'],'rows',flush=True)
        return previous
    out, cp = paths(project,release)
    out.parent.mkdir(parents=True,exist_ok=True)
    temp = out.with_suffix('.parquet.partial')
    users = set()
    rows_total = 0
    snapshots = []
    print(f'[START] {release}: {len(entries)} LDAP snapshots',flush=True)
    with pq.ParquetWriter(temp,schema(),compression='zstd') as writer:
        for spec,rows,accounts in iter_snapshots(data_dir/f'{release}.tar.bz2',entries,release):
            writer.write_table(pa.Table.from_pylist(rows,schema=schema()))
            users.update(accounts)
            rows_total += len(rows)
            snapshots.append(dict(member=spec['member'],month=spec['snapshot_month'],rows=len(rows),
                                  unique_users=len(accounts),duplicate_user_rows=len(rows)-len(accounts),
                                  source_columns=spec['header']))
            print(f'  {spec["snapshot_month"]}: {len(rows):,} rows',flush=True)
    require(len(snapshots)==len(entries) and rows_total==sum(e['expected_rows'] for e in entries),'LDAP inventory incomplete')
    audit = read_json(project/'reports'/f'{release}_release_audit.json')
    require(users == set(audit['ldap_users']), f'LDAP roster differs from Phase 1: {release}')
    with pq.ParquetFile(temp) as f:
        require(f.metadata.num_rows==rows_total and f.schema_arrow.equals(schema(),check_metadata=False),'LDAP Parquet validation failed')
    require(signature(project,data_dir,plan,release)==sig, 'Source changed during extraction')
    digest = sha256_file(temp)
    temp.replace(out)
    require(sha256_file(out)==digest,'LDAP output copy checksum mismatch')
    result = dict(release=release,status='PASS',coverage='PRESENT' if entries else 'NO_LDAP_IN_AUDIT',
                  snapshots=len(snapshots),rows=rows_total,unique_users=len(users),
                  duplicate_user_rows=sum(x['duplicate_user_rows'] for x in snapshots),
                  snapshot_details=sorted(snapshots,key=lambda x:x['month']),signature=sig,
                  output_path=str(out),output_sha256=digest,
                  effective_date_verified=False,validated_at=datetime.now(timezone.utc).isoformat())
    write_json(cp,result)
    print('[PASS]',release,rows_total,'rows',flush=True)
    return result
