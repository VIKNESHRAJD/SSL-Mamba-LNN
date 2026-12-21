import numpy as np
from scipy.special import expit,logit

def check(v):
    if not (np.isfinite(v).all() and ((v>=0)&(v<=1)).all()):
        raise ValueError('Invalid probabilities')

def transform(v,params):
    check(v)
    if params['slope']<=0: raise ValueError('Invalid slope')
    q=expit(params['slope']*logit(np.clip(v.astype(float),1e-12,1-1e-12))+params['intercept'])
    check(q)
    return q

def assign(v,rule):
    v=np.asarray(v,dtype=float)
    check(v)
    return sum((v>=(np.inf if rule[k] is None else rule[k])).astype(int) for k in ['warning','high'])

def choose(v,y,costs):
    check(v)
    if v.ndim!=1 or v.shape!=y.shape or not np.isin(y,[-1,0,1]).all() or not {0,1}.issubset(set(y)):
        raise ValueError('Need aligned labels and both known classes')
    # Use every distinct score as a boundary. Unknown labels contribute zero cost.
    levels,ix,n=np.unique(v,return_inverse=True,return_counts=True)
    counts=np.stack([np.bincount(ix[y==k],minlength=len(n)) for k in [0,1]],axis=1)
    pref=np.vstack([np.zeros(3,dtype=int),np.cumsum(counts@np.array(costs).T,axis=0)])
    # For each High boundary j, minimise L(i)-W(i) over i <= j.
    diff=pref[:,0]-pref[:,1]
    indices=np.arange(len(pref))
    i=np.maximum.accumulate(np.where(diff==np.minimum.accumulate(diff),indices,0))
    loss=diff[i]+pref[:,1]+pref[-1,2]-pref[:,2]
    j=int(np.lexsort((-indices,-i,loss))[0])
    cut=lambda k: None if k==len(levels) else float(levels[k])
    return dict(warning=cut(i[j]),high=cut(j),loss=int(loss[j]))

def report(v,y,g,rule,costs):
    z=assign(v,rule)
    ok=y>=0
    m=np.array(costs)
    ratio=lambda a,b:float(a/b) if b else None
    lo,w,h=map(int,np.bincount(z,minlength=3))
    out=dict(rows=len(y),known=int(ok.sum()),unknown=int((~ok).sum()),positive_groups=len(set(g[y==1])),low=lo,warning=w,high=h,alerts_per_1000=1000*(w+h)/len(y),alerted_groups=len(set(g[z>0])),loss=int(m[z[ok],y[ok]].sum()),best_constant_loss=int(m[:,y[ok]].sum(axis=1).min()))
    for k,prefix in [(1,''),(2,'high_')]:
        tp,fp,fn,tn=[int(np.sum(mask)) for mask in [(z>=k)&(y==1),(z>=k)&(y==0),(z<k)&(y==1),(z<k)&(y==0)]]
        out.update({prefix+key:value for key,value in dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=ratio(tp,tp+fp),recall=ratio(tp,tp+fn),f1=ratio(2*tp,2*tp+fp+fn)).items()})
    return out

def selftest():
    rng=np.random.default_rng(18)
    for _ in range(40):
        v=rng.integers(0,6,12)/5
        y=rng.integers(-1,2,12)
        y[:2]=[0,1]
        m=np.array([[0,10],[1,2],[5,0]])
        best=choose(v,y,m)
        ok=y>=0
        def key(z):
            return (int(m[z[ok],y[ok]].sum()),int((z>0).sum()),int((z==2).sum()))
        bounds=[*np.unique(v),np.inf]
        brute=min(key((v>=a).astype(int)+(v>=b).astype(int)) for a in bounds for b in bounds if a<=b)
        if key(assign(v,best))!=brute or best['loss']!=brute[0]: raise ValueError('Search failed')
