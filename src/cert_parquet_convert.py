"""CERT Phase 2 staging conversion. No ground-truth fields are written to events.
Run one release at a time; checkpoints are per archive member, not per byte.
"""
import bz2
import csv
import hashlib
import json
import shutil
import tarfile
import tempfile
from contextlib import nullcontext
from datetime import datetime
from itertools import chain
from pathlib import Path

# VERSION is the persisted checkpoint compatibility identifier.
VERSION = '0.2.0-converter-v1'
ENGINE_REVISION = '0.2.0-converter-v1.2-fast-timestamp'
RELEASES = ('r1','r2','r3.1','r3.2','r4.1','r4.2','r5.1','r5.2','r6.1','r6.2')
MODALITIES = {'logon','device','file','http','email'}
LEGACY_EMAIL = {'r2':['id','date','to','from'], **{r:['id','date','to','from','size','attachments','content'] for r in ('r3.1','r3.2')}}


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.partial')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    tmp.replace(path)


def make_plan(project, data_dir):
    project, data_dir = Path(project), Path(data_dir)
    plan = []
    for release in RELEASES:
        audit = read_json(project/'reports'/f'{release}_release_audit.json')
        if not audit['scan_completed']:
            raise ValueError(f'Incomplete audit: {release}')
        source = data_dir/f'{release}.tar.bz2'
        stat = source.stat()
        seen = set()
        for f in audit['files']:
            name = Path(f['filename'])
            mod = name.stem.lower()
            if name.suffix.lower() != '.csv' or mod not in MODALITIES:
                continue
            if mod in seen:
                raise ValueError(f'Duplicate activity member: {release}/{mod}')
            seen.add(mod)
            header = f['columns']
            headerless = release == 'r1' and mod == 'http'
            legacy_email = release in LEGACY_EMAIL and mod == 'email'
            if headerless or legacy_email:
                legacy = read_json(project/'data/processed/legacy_audit'/f'{release}_legacy_audit.json')
                if not legacy['scan_completed'] or legacy['target_schema']['filename'] != f['filename']:
                    raise ValueError(f'Legacy report mismatch: {release}/{mod}')
                if int(legacy['target_schema']['size_bytes']) != int(f['size_bytes']):
                    raise ValueError('Legacy source member size differs')
                header = ['id','date','user','pc','url'] if headerless else LEGACY_EMAIL[release]
                if not headerless and legacy['target_schema']['columns'] != header:
                    raise ValueError('Legacy header differs from adapter')
                if bool(legacy['target_schema']['header_detected']) == headerless:
                    raise ValueError('Legacy header detection differs')
                expected = int(legacy['total_records'])
            else:
                if f['status'] != 'SCANNED' or int(f['malformed_rows']) != 0:
                    raise ValueError(f'Unresolved source schema/rows: {release}/{mod}')
                expected = int(f['total_rows'])
            if len(set(header)) != len(header) or not {'id','date'}.issubset(header):
                raise ValueError('Invalid schema')
            if not legacy_email and 'user' not in header:
                raise ValueError('Missing recorded account')
            plan.append(dict(release=release, modality=mod, member=f['filename'],
                member_bytes=int(f['size_bytes']), header=header, headerless=headerless,
                legacy_email=legacy_email, expected_rows=expected,
                archive_size=stat.st_size, archive_mtime_ns=stat.st_mtime_ns,
                phase1_archive_sha256=audit['sha256']))
    if len(plan) != 47:
        raise ValueError(f'Expected 47 observed activity files, found {len(plan)}')
    return plan


def event_schema():
    import pyarrow as pa
    return pa.schema([
        pa.field('release',pa.string(),False),pa.field('modality',pa.string(),False),
        pa.field('event_id',pa.string(),False),pa.field('event_time',pa.timestamp('us'),False),
        pa.field('raw_timestamp',pa.string(),False),pa.field('event_account',pa.string()),
        pa.field('pc',pa.string()),pa.field('source_file',pa.string(),False),
        pa.field('source_record',pa.int64(),False),pa.field('activity',pa.string()),
        pa.field('payload_json',pa.string(),False)])


def parse_event_timestamp(raw_time):
    """Fast path for canonical CERT timestamps; original parser for all others."""
    t = raw_time.strip()
    if (len(t) == 19 and t[2] == '/' and t[5] == '/' and t[10] == ' '
            and t[13] == ':' and t[16] == ':'):
        digits = t[:2] + t[3:5] + t[6:10] + t[11:13] + t[14:16] + t[17:19]
        if digits.isascii() and digits.isdigit():
            return datetime.fromisoformat(t[6:10] + '-' + t[:2] + '-' + t[3:5] + 'T' + t[11:])
    return datetime.strptime(t, '%m/%d/%Y %H:%M:%S')


def normalize(spec, row, number):
    header = spec['header']
    if len(row) != len(header):
        raise ValueError(f'Wrong width: {len(row)} instead of {len(header)}')
    original = dict(zip(header,row))
    event_id = original['id'].strip()
    if not event_id:
        raise ValueError('Missing event ID')
    raw_time = original['date']
    stamp = parse_event_timestamp(raw_time)
    account = original.get('user','').strip() or None
    if not spec['legacy_email'] and account is None:
        raise ValueError('Missing recorded account')
    payload = {k:v for k,v in original.items() if k not in {'id','date','user','pc','activity'}}
    if spec['legacy_email']:
        payload['account_attribution_status'] = 'UNRESOLVED_LEGACY_EMAIL'
    return dict(release=spec['release'],modality=spec['modality'],event_id=event_id,
        event_time=stamp,raw_timestamp=raw_time,event_account=account,
        pc=original.get('pc','').strip() or None,source_file=spec['member'],
        source_record=number,activity=original.get('activity'),
        payload_json=json.dumps(payload,ensure_ascii=False))


def source_rows(stream,spec):
    def lines():
        first = stream.readline()
        if first:
            yield first.decode('utf-8-sig')
        for line in stream:
            yield line.decode('utf-8')
    reader = csv.reader(lines(),strict=True)
    first = next(reader,None)
    if first is None:
        raise ValueError('Empty source')
    if spec['headerless']:
        return chain([first],reader)
    if [s.strip().lower() for s in first] != spec['header']:
        raise ValueError('Source header differs from audited schema')
    return reader


def output_paths(project,spec):
    project = Path(project)
    r,m = spec['release'],spec['modality']
    out = project/'data/processed/parquet_v1'/f'release={r}'/f'modality={m}'/'part-00000.parquet'
    ck = project/'checkpoints/phase2_members'/f'{r}_{m}.json'
    return out,ck


def validate_parquet(path,spec):
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(path)
    if not pf.schema_arrow.equals(event_schema(),check_metadata=False):
        raise ValueError(f'Parquet schema mismatch: {path}')
    if pf.metadata.num_rows != spec['expected_rows']:
        raise ValueError(f'Parquet row count mismatch: {path}')


def completed(project,spec,verify_hash=True):
    out,ck = output_paths(project,spec)
    if not ck.exists():
        return False
    record = read_json(ck)
    if record.get('spec') != spec or record.get('version') != VERSION:
        raise ValueError(f'Stale checkpoint: {ck}; review before reconversion')
    if record.get('status') != 'CONVERTED' or not out.is_file():
        raise ValueError(f'Missing or incomplete checkpoint output: {out}')
    validate_parquet(out,spec)
    if out.stat().st_size != record['output_bytes']:
        raise ValueError(f'Output size mismatch: {out}')
    if verify_hash and sha256_file(out) != record['sha256']:
        raise ValueError(f'Output checksum mismatch: {out}')
    return True


def mark(project,spec,out,digest,origin):
    _,ck = output_paths(project,spec)
    record = dict(version=VERSION,status='CONVERTED',spec=spec,rows=spec['expected_rows'],
                  output_bytes=out.stat().st_size,sha256=digest,origin=origin)
    write_json(ck,record)
    return record


def adopt_pilots(project,plan):
    project = Path(project)
    for spec in plan:
        key = (spec['release'],spec['modality'])
        if key not in {('r4.2','file'),('r1','http')}:
            continue
        if completed(project,spec):
            continue
        out,_ = output_paths(project,spec)
        r,m = key
        old = read_json(project/'checkpoints'/f'{r}_{m}_conversion_checkpoint.json')
        expected_status = 'PILOT_VALIDATED' if r == 'r4.2' else 'CONVERSION_VALIDATED'
        if old['status'] != expected_status or old['records'] != spec['expected_rows'] or Path(old['output_path']) != out:
            raise ValueError('Existing pilot checkpoint not valid')
        if old['parquet_size_bytes'] != out.stat().st_size:
            raise ValueError('Existing pilot size differs')
        if r == 'r4.2' and old['verified_annotations'] != 10:
            raise ValueError('Pilot annotation validation missing')
        if r == 'r1' and not old['first_record_preserved']:
            raise ValueError('First record preservation not confirmed')
        validate_parquet(out,spec)
        digest = sha256_file(out)
        if 'sha256' in old and digest != old['sha256']:
            raise ValueError('Pilot checksum differs')
        mark(project,spec,out,digest,'ADOPTED_VALIDATED_PILOT')
        print(f'Adopted {r}/{m}: {spec["expected_rows"]:,}',flush=True)


def convert_release(project,data_dir,plan,release,local_dir='/content',batch_size=50_000):
    import pyarrow as pa
    import pyarrow.parquet as pq
    project,data_dir = Path(project),Path(data_dir)
    csv.field_size_limit(10_000_000)
    if batch_size < 1:
        raise ValueError('Invalid batch size')
    selected = [s for s in plan if s['release']==release]
    if not selected:
        raise ValueError(f'Unknown release: {release}')
    pending = {}
    for s in selected:
        if completed(project,s):
            print('Verified checkpoint:',s['member'],flush=True)
        else:
            out,_ = output_paths(project,s)
            if out.exists():
                raise FileExistsError(f'Uncheckpointed output {out}; do not overwrite, review first')
            pending[s['member']] = s
    if not pending:
        return
    path = data_dir/f'{release}.tar.bz2'
    st = path.stat()
    if any((s['archive_size'],s['archive_mtime_ns']) != (st.st_size,st.st_mtime_ns) for s in selected):
        raise ValueError('Archive stat changed since plan creation')
    # Recheck against the Phase 1 verified archive digest once before conversion.
    digest = sha256_file(path)
    if any(s['phase1_archive_sha256'] != digest for s in selected):
        raise ValueError('Source archive SHA-256 differs from Phase 1 audit')
    with bz2.BZ2File(path,'rb') as decompressed:
        with tarfile.open(fileobj=decompressed,mode='r|',bufsize=1024*1024) as archive:
            for member in archive:
                if not member.isfile() or member.name not in pending:
                    continue
                s = pending[member.name]
                if member.size != s['member_bytes']:
                    raise ValueError('Archive member size differs')
                out,_ = output_paths(project,s)
                out.parent.mkdir(parents=True,exist_ok=True)
                # Prefer local staging; large members may not fit in Colab's scratch disk.
                # In that case write the compressed Parquet to a Drive-side partial file.
                local_free = shutil.disk_usage(local_dir).free
                use_local = local_free >= member.size + 1024**3
                partial = out.with_suffix('.partial')
                if partial.exists():
                    print('Removing incomplete staging file:', partial.name, flush=True)
                    partial.unlink()  # No concurrent conversion jobs are supported.
                print('Converting:', member.name, flush=True)
                print('Staging mode:', 'LOCAL' if use_local else 'DIRECT_DRIVE',
                      '| free local GiB:', round(local_free / 1024**3, 2), flush=True)
                try:
                    context = tempfile.TemporaryDirectory(dir=local_dir) if use_local else nullcontext(None)
                    with context as temp:
                        staging = Path(temp)/'part.parquet' if use_local else partial
                        count=0
                        with archive.extractfile(member) as stream:
                            with pq.ParquetWriter(staging,event_schema(),compression='zstd') as writer:
                                batch=[]
                                for number,row in enumerate(source_rows(stream,s),1):
                                    try:
                                        batch.append(normalize(s,row,number))
                                    except (ValueError,TypeError) as exc:
                                        raise ValueError(f'{member.name} record {number}: {exc}') from exc
                                    count=number
                                    if len(batch)>=batch_size:
                                        writer.write_table(pa.Table.from_pylist(batch,schema=event_schema()))
                                        batch.clear()
                                        if use_local and shutil.disk_usage(local_dir).free < 1024**3:
                                            raise OSError('Local scratch space fell below 1 GiB; retry with more space')
                                    if count%1_000_000==0:
                                        print(f'{count:,} rows',flush=True)
                                if batch:
                                    writer.write_table(pa.Table.from_pylist(batch,schema=event_schema()))
                        if count!=s['expected_rows']:
                            raise ValueError(f'Expected {s["expected_rows"]} rows; found {count}')
                        validate_parquet(staging,s)
                        digest_out=sha256_file(staging)
                        if use_local:
                            shutil.copyfile(staging,partial)
                        validate_parquet(partial,s)
                        if sha256_file(partial)!=digest_out:
                            raise IOError('Staging checksum verification failed')
                        partial.replace(out)
                        mark(project,s,out,digest_out,
                             'STREAM_CONVERSION' if use_local else 'DIRECT_DRIVE_STREAM_CONVERSION')
                finally:
                    # Remove only this member's incomplete staging file. Never remove a final output.
                    if partial.exists():
                        partial.unlink()
                del pending[member.name]
                print(f'CHECKPOINT SAVED: {s["modality"]} — {count:,} rows',flush=True)
                if not pending:
                    break
    if pending:
        raise ValueError(f'Missing archive members: {list(pending)}')
    print('RELEASE COMPLETE:',release,flush=True)


def progress(project,plan):
    records=[]
    for s in plan:
        out,ck=output_paths(project,s)
        done=completed(project,s,verify_hash=False)
        records.append(dict(release=s['release'],modality=s['modality'],expected_rows=s['expected_rows'],
            converted_rows=s['expected_rows'] if done else 0,output_bytes=out.stat().st_size if done else 0,
            status='CONVERTED' if done else ('UNVERIFIED_OUTPUT' if out.exists() else 'PENDING')))
    return records
