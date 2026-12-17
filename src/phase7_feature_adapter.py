"""Load accepted Phase 7 candidate masks; this adapter never reads target data."""
from pathlib import Path
import json,hashlib,importlib.util

def _sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''): h.update(b)
    return h.hexdigest()
def load_candidate(project,candidate_id='ALL_SESSION_FEATURES'):
    p=Path(project).resolve(); k=json.loads((p/'checkpoints/phase7_checkpoint.json').read_text())
    if k['status']!='PHASE7_OPTIONAL_SCREENING_PASSED_WITH_LIMITATIONS' or not k['phase8_baseline_engineering_ready'] or not all(k['checks'].values()): raise ValueError('Phase 7 not accepted')
    if _sha(p/'checkpoints/phase6_checkpoint.json')!=k['phase6_checkpoint_sha256'] or _sha(Path(__file__))!=k['adapter_sha256']: raise ValueError('Upstream or adapter changed')
    files={x['path']:x['sha256'] for x in k['files']}
    def get(r):
        f=(p/r).resolve()
        if not f.is_relative_to(p) or _sha(f)!=files[r]: raise ValueError('Invalid artifact: '+r)
        return f
    reg=json.loads(get(k['candidate_registry']).read_text()); chosen=[c for c in reg['candidates'] if c['candidate_id']==candidate_id]
    if len(chosen)!=1: raise ValueError('Unknown candidate')
    spec=importlib.util.spec_from_file_location('phase7_screen_core',get(k['screen_core'])); core=importlib.util.module_from_spec(spec); spec.loader.exec_module(core)
    return lambda sample: core.apply_candidate(sample,chosen[0],reg['session_feature_order'])
