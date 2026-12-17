def token_mask(valid,rng,p=.20):
    # Do not mask the first valid token: ensure causal observed context. At least one target for >=2 observations.
    out=np.zeros_like(valid,dtype=bool)
    for i in range(len(valid)):
        ids=np.flatnonzero(valid[i]); candidates=ids[1:]
        if len(candidates):
            n=min(len(candidates),max(1,round(len(ids)*p))); out[i,rng.choice(candidates,size=n,replace=False)]=True
    return out

def corrupt(d,s,sv,delta,rng,p=.20):
    # Input channels are the exact Phase 9 layout: values, masks, activity flags, timing.
    dm=d[...,11:22].astype(bool); sm=s[...,10:20].astype(bool)
    dh=token_mask(dm.any(-1),rng,p); sh=token_mask(sv&sm.any(-1),rng,p)
    dt=dm&dh[...,None]; st=sm&sh[...,None]; dc=d.copy(); sc=s.copy(); elapsed=delta.copy()
    dc[dh]=0; sc[sh]=0; elapsed[sh]=0
    # Next session carries timing derived from the hidden session; suppress those direct side channels.
    nxt=np.zeros_like(sh); nxt[:,1:]=sh[:,:-1]; suppress=nxt|sh
    sc[...,9][suppress]=0; sc[...,19][suppress]=0; sc[...,25][suppress]=0; sc[...,26][suppress]=0; elapsed[suppress]=0
    return (np.concatenate([dc,dh[...,None]],-1).astype(np.float32),np.concatenate([sc,sh[...,None]],-1).astype(np.float32),sv,elapsed,d[...,:11].copy(),s[...,:10].copy(),dt,st)

def masked_sse(pred,target,mask):
    # Select only observed artificial-mask targets; no naturally unavailable or padded values.
    diff=(pred.float()-target.float())[mask]; return diff.square().sum(),int(mask.sum().item())
