import hashlib, math, os
from pathlib import Path
import numpy as np
import torch

TASKS=('survival','auxiliary')
def draw_ids(seed,step,task,n,batch):
    # Counter-based independent task streams; global TRAIN rows, with replacement.
    rng=np.random.default_rng(np.random.SeedSequence([seed,step,TASKS.index(task)]))
    return rng.integers(0,n,size=batch,dtype=np.int64)

def draw_batch(data,releases,seed,step,task,batch):
    counts=[len(data['TRAIN',r,task]) for r in releases]
    offsets=np.cumsum([0,*counts])
    ids=draw_ids(seed,step,task,int(offsets[-1]),batch)
    pieces=[]; n_by_release={r:0 for r in releases}
    for i,r in enumerate(releases):
        take=ids[(ids>=offsets[i])&(ids<offsets[i+1])]-offsets[i]
        n_by_release[r]=int(len(take))
        if len(take): pieces.append(data['TRAIN',r,task].batch(take))
    f=tuple(torch.cat([p[0][j] for p in pieces],dim=0) for j in range(4))
    return f,torch.cat([p[1] for p in pieces],dim=0),torch.cat([p[2] for p in pieces],dim=0),n_by_release,ids

def lr_at(step,total,warmup,base):
    if step<=warmup: return base*step/warmup
    return base*(.1+.9*.5*(1+math.cos(math.pi*(step-warmup)/(total-warmup))))

def cpu_state(model): return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}

def atomic_torch(path,state):
    p=Path(path); tmp=p.with_suffix('.partial')
    torch.save(state,tmp); os.replace(tmp,p)

def atomic_array(path,arr):
    p=Path(path); tmp=p.with_suffix('.partial')
    with open(tmp,'wb') as f: np.save(f,arr,allow_pickle=False)
    os.replace(tmp,p)

def objective_step(model,opt,heads,sbatch,abatch,sw,aw,gamma,mu,lambda_aux,clip,lr,mode="adaptive"):
    model.train(); opt.zero_grad(set_to_none=True)
    for group in opt.param_groups: group['lr']=lr
    sf,ev,risk=sbatch[:3]
    ls=heads.survival_loss(model(*sf,task='survival',mode=mode),ev,risk,sw,mu)
    if not torch.isfinite(ls): raise FloatingPointError('Nonfinite survival loss')
    ls.backward()
    af,y,mask=abatch[:3]
    la=heads.auxiliary_loss(model(*af,task='auxiliary',mode=mode),y,mask,aw,gamma)
    if not torch.isfinite(la): raise FloatingPointError('Nonfinite auxiliary loss')
    (lambda_aux*la).backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),clip,error_if_nonfinite=True)
    if not all(p.grad is not None for p in model.parameters() if p.requires_grad): raise RuntimeError('Disconnected parameter')
    opt.step()
    return float(ls.detach()),float(la.detach()),float(norm.detach())
