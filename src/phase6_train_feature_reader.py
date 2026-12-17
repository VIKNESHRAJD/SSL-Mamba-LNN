"""Phase 6 feature reader. TRAIN only; identifiers are metadata, never predictors."""
from pathlib import Path
import hashlib,json,importlib.util
import pandas as pd

def _sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def _load(p): return json.loads(Path(p).read_text())
class TrainingFeatures:
    def __init__(self,project,release,task,*,role='TRAIN',experiment='A_GROUPED'):
        if release not in ('r4.2','r5.2') or task not in ('survival','auxiliary') or role!='TRAIN' or experiment!='A_GROUPED':
            raise PermissionError('Phase 6 feature reader accepts TRAIN/A_GROUPED only')
        p=Path(project).resolve(); ck=_load(p/'checkpoints/phase6_checkpoint.json')
        if ck['status']!='PHASE6_FEATURES_PASSED_WITH_LIMITATIONS' or not ck['phase7_feature_selection_ready'] or not all(ck['checks'].values()): raise ValueError('Phase 6 not accepted')
        if _sha(Path(__file__))!=ck['loader_sha256'] or _sha(p/'checkpoints/phase5_hardening_checkpoint.json')!=ck['phase5_hardening_sha256'] or _sha(p/'checkpoints/phase4_checkpoint.json')!=ck['phase4_checkpoint_sha256']: raise ValueError('Source or upstream evidence changed')
        files={x['path']:x['sha256'] for x in ck['files']}; out=Path(ck['output_directory'])
        def verified(name):
            rel=(out/name).as_posix(); path=(p/rel).resolve()
            if not path.is_relative_to(p) or _sha(path)!=files[rel]: raise ValueError('Feature artifact changed: '+name)
            return path
        spec=importlib.util.spec_from_file_location('phase6_feature_core',verified('phase6_feature_core.py')); self.core=importlib.util.module_from_spec(spec); spec.loader.exec_module(self.core)
        self.daily=pd.read_parquet(verified(f'{release}_daily_features.parquet'))
        self.session=pd.read_parquet(verified(f'{release}_session_features.parquet'))
        self.index=pd.read_parquet(verified(f'{release}_{task}_feature_index.parquet'))
        self.scaler=_load(verified('training_scaler.json'))
    def __len__(self): return len(self.index)
    def __getitem__(self,i):
        return self.core.window(self.daily,self.session,self.index.iloc[i],self.scaler)
    def key(self,i):
        row=self.index.iloc[i]; return (row.release,row.employee_key,row.cutoff)
