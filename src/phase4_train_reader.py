'''Phase 5: verified TRAIN-only streaming reader for primary experiment A.
Procedural safeguard only: not an operating-system security boundary.
Use the explicit project path. No validation/calibration/test loader is exposed here.
'''
from pathlib import Path
from contextlib import contextmanager
import hashlib, json, tempfile

DEV=('r4.2','r5.2')
TARGETS={'survival':'forecast_targets','auxiliary':'auxiliary_labels'}

def _sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def _load(path): return json.loads(Path(path).read_text())
def _verify(root,relative,digest):
    p=(root/relative).resolve()
    if not p.is_relative_to(root) or not p.is_file() or _sha(p)!=digest:
        raise ValueError('Missing or changed registered input')
    return p
def _guard(release,task,role,experiment):
    if release not in DEV or task not in TARGETS or role!='TRAIN' or experiment!='A_GROUPED':
        raise PermissionError('Phase 5 accepts only A_GROUPED / TRAIN / r4.2 or r5.2 / known task')
def _q(s): return "'"+str(s).replace("'","''")+"'"
@contextmanager
def training_batches(project, release, task, *, role='TRAIN', experiment='A_GROUPED', batch_size=32768):
    _guard(release,task,role,experiment)
    p=Path(project).resolve()
    h=_load(p/'checkpoints/phase4_hardening_checkpoint.json')
    if h['status']!='PHASE4_HARDENING_PASSED_WITH_LIMITATIONS' or not h['phase5_training_only_eda_ready'] or not h['checks'].get('training_reader_smoke') or not all(h['checks'].values()): raise ValueError('Hardening gate is not accepted')
    with _training_batches(p,release,task,h,batch_size=batch_size) as reader:
        yield reader

@contextmanager
def _training_batches(project, release, task, h, *, batch_size=32768):
    role='TRAIN'; experiment='A_GROUPED'
    _guard(release,task,role,experiment)
    if not isinstance(batch_size,int) or not 1<=batch_size<=65536: raise ValueError('Invalid batch size')
    import duckdb
    p=Path(project).resolve(); c=p/'checkpoints'
    if _sha(Path(__file__))!=h['training_loader_sha256']: raise ValueError('Training loader source changed')
    k=_load(_verify(p,'checkpoints/phase4_checkpoint.json',h['phase4_checkpoint_sha256']))
    m=_load(_verify(p,k['manifest'],k['manifest_sha256']))
    if h['partition_manifest_sha256']!=k['manifest_sha256'] or not m['partitions_frozen']: raise ValueError('Frozen manifest mismatch')
    p3=_load(_verify(p,'checkpoints/phase3_checkpoint.json',h['phase3_checkpoint_sha256']))
    files={x['path']:x['sha256'] for x in m['files']}; raw={x['path']:x['sha256'] for x in p3['outputs']}
    out=Path(k['manifest']).parent
    idx=str(out/f'{release}_{task}_partition_index.parquet'); reg=str(out/'employee_partition_registry.parquet'); src=f'data/phase3_v1/{release}_{TARGETS[task]}.parquet'
    ix=_verify(p,idx,files[idx]); roster=_verify(p,reg,files[reg]); source=_verify(p,src,raw[src])
    time='s.cutoff' if task=='survival' else 's.day+INTERVAL 1 DAY'
    projection='s.*' if task=='survival' else 's.*, i.cutoff'
    sql=f'''SELECT {projection} FROM read_parquet({_q(source)}) s
      JOIN read_parquet({_q(ix)}) i ON s.release=i.release AND s.employee_key=i.employee_key AND {time}=i.cutoff
      JOIN read_parquet({_q(roster)}) e ON i.release=e.release AND i.employee_key=e.employee_key
      WHERE i.role='TRAIN' AND e.role='TRAIN' AND i.task_eligible AND e.task_candidate AND NOT e.quarantine AND i.release={_q(release)}'''
    with tempfile.TemporaryDirectory(prefix='ssl-train-') as temp:
        con=duckdb.connect()
        try:
            con.execute("SET memory_limit='1GB'"); con.execute('SET threads=1'); con.execute(f'SET temp_directory={_q(temp)}')
            yield con.execute(sql).fetch_record_batch(rows_per_batch=batch_size)
        finally: con.close()
