"""Phase 7 association screening and reusable masks; no causal identification."""
import numpy as np
import pandas as pd

def need(ok,msg):
    if not bool(ok): raise ValueError(msg)

def window_means(x,m,lo,hi,gap_col):
    """Prefix sums; first retained gap masked exactly as in Phase 6."""
    x=np.asarray(x,dtype=np.float64); m=np.asarray(m,dtype=bool); lo=np.asarray(lo,dtype=np.int64); hi=np.asarray(hi,dtype=np.int64)
    need(x.shape==m.shape and x.ndim==2 and np.all((lo>=0)&(hi<=len(x))&(hi>lo)),'Invalid window bounds')
    v=np.where(m,x,0); sums=np.vstack([np.zeros((1,x.shape[1])),np.cumsum(v,axis=0)]); ns=np.vstack([np.zeros((1,x.shape[1]),dtype=np.int64),np.cumsum(m,axis=0,dtype=np.int64)])
    a=sums[hi]-sums[lo]; n=ns[hi]-ns[lo]
    a[:,gap_col]-=v[lo,gap_col]; n[:,gap_col]-=m[lo,gap_col].astype(np.int64)
    return np.divide(a,n,out=np.full(a.shape,np.nan),where=n>0)

def group_summary(values,labels,features):
    """Return sufficient statistics for each known label; -1/unknown excluded."""
    out=[]
    for label in (0,1):
        a=values[np.asarray(labels)==label]; n=np.isfinite(a).sum(0); sums=np.nansum(a,axis=0)
        for j,f in enumerate(features): out.append((label,f,int(n[j]),float(sums[j])))
    return out

def contrast(table,features,releases,min_groups=5,reps=200,seed=41027):
    """Cluster bootstrap uses same group multiplicity across release and class."""
    rows=[]; rng=np.random.default_rng(seed)
    groups=sorted(table.group_id.unique()); gid={g:i for i,g in enumerate(groups)}
    # Poisson cluster bootstrap; uncertainty is exploratory, not a confidence guarantee.
    w=rng.poisson(1,size=(reps,len(groups))).astype(np.float64)
    for f in features:
        deltas=[]; boot=[]; supports=[]
        for r in releases:
            means=[]; bs=[]; counts=[]
            for lab in (0,1):
                z=table[(table.release==r)&(table.feature==f)&(table.label==lab)&(table.valid_landmarks>0)]
                need(not z.group_id.duplicated().any(),'Duplicate group class feature')
                a=z.mean_summary.to_numpy(float); counts.append(len(a)); means.append(float(a.mean()) if len(a) else np.nan)
                ww=w[:,[gid[g] for g in z.group_id]]; den=ww.sum(1)
                bs.append(np.divide(ww@a,den,out=np.full(reps,np.nan),where=den>0))
            supports.append(counts); deltas.append(means[1]-means[0]); boot.append(bs[1]-bs[0])
        valid=all(min(c)>=min_groups for c in supports) and np.isfinite(deltas).all()
        d=float(np.mean(deltas)) if valid else np.nan
        b=np.mean(boot,axis=0); b=b[np.isfinite(b)]
        rows.append({'feature':f,'signed_effect':d,'score':abs(d),'supported':bool(valid),'release_effects':deltas,'supports':supports,'bootstrap_valid':len(b),'bootstrap_p05':float(np.quantile(b,.05)) if valid and len(b) else np.nan,'bootstrap_p95':float(np.quantile(b,.95)) if valid and len(b) else np.nan,'bootstrap_same_sign':float(np.mean(np.sign(b)==np.sign(d))) if valid and len(b) and d!=0 else np.nan,'same_direction_across_releases':bool(valid and np.all(np.sign(deltas)==np.sign(d)) and d!=0)})
    return rows

def mad_candidates(rows,features,ks=(.5,1.,2.),top_n=3):
    supported=[r for r in rows if r['supported'] and np.isfinite(r['score'])]
    ranked=sorted(supported,key=lambda r:(-r['score'],features.index(r['feature'])))
    candidates=[{'candidate_id':'ALL_SESSION_FEATURES','features':list(features),'method':'no_selection_control','threshold':None,'fallback':False}]
    scores=np.array([r['score'] for r in ranked]); median=float(np.median(scores)) if len(scores) else None; mad=float(np.median(np.abs(scores-median))) if len(scores) else None
    for k in ks:
        threshold=median+k*mad if mad is not None else None
        picked=[r['feature'] for r in ranked if threshold is not None and mad>1e-12 and r['score']>threshold]
        fallback=len(picked)<min(top_n,len(ranked)) or mad is None or mad<=1e-12
        if fallback: picked=[r['feature'] for r in ranked[:top_n]]
        if not picked: picked=list(features)
        candidates.append({'candidate_id':f'MAD_K{k:g}','features':[f for f in features if f in picked],'method':'upper_tail_MAD_or_rank_fallback','threshold':threshold,'fallback':bool(fallback)})
    seen={}
    for c in candidates:
        key=tuple(c['features']); c['canonical_id']=seen.setdefault(key,c['candidate_id']); c['feature_mask']=[f in key for f in features]
    return {'median':median,'mad':mad,'supported_features':len(ranked),'candidates':candidates,'selected_candidate':None}

def apply_candidate(sample,candidate,features):
    """Fixed tensor shape; excluded values and their feature masks zeroed. Keep other masks/time."""
    keep=np.asarray(candidate['feature_mask'],dtype=bool)
    need(keep.shape==(len(features),) and keep.any(),'Invalid feature mask')
    need([f for f,k in zip(features,keep) if k]==candidate['features'],'Feature order mismatch')
    out=dict(sample); x=np.asarray(sample['session_x']); m=np.asarray(sample['session_feature_mask'],dtype=bool)
    need(x.shape==m.shape and x.shape[-1]==len(features),'Input shape mismatch')
    out['session_x']=np.where(keep,x,0); out['session_feature_mask']=m&keep
    return out
