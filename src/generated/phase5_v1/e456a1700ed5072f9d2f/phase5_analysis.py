"""Phase 5 TRAIN-only aggregate statistics and candidate weighting. No model fitting."""
import numpy as np
import pandas as pd
H=(1,7,30)
def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def aggregate(batches, roster, release, task):
    # Dense counters indexed by verified training employee, not full landmark tables.
    keys=pd.Index(roster.employee_key); n=len(keys)
    need(keys.is_unique and n>0,'Invalid employee index')
    counts=np.zeros((n,3 if task=='survival' else 1,3),dtype=np.int64) # label -1,0,1
    obs=np.zeros((n,31),dtype=np.int64); evt=np.zeros_like(obs)
    history=np.zeros(31,dtype=np.int64); activity=np.zeros(8,dtype=np.int64)
    months={}; total=0; low=None; high=None
    for batch in batches:
        d=batch.to_pandas(); k=keys.get_indexer(d.employee_key); t=len(d)
        need((k>=0).all() and d.release.eq(release).all(),'Reader returned foreign employee or release')
        need(not d[['employee_key','cutoff']].isna().any().any(),'Null sample key')
        cutoff=pd.to_datetime(d.cutoff); need(cutoff.eq(cutoff.dt.normalize()).all(),'Non-midnight cutoff')
        if t:
            lo=cutoff.min(); hi=cutoff.max(); low=lo if low is None else min(low,lo); high=hi if high is None else max(high,hi)
        if task=='survival':
            e=d.event_bin.to_numpy(dtype=np.int64); o=d.observed_bins.to_numpy(dtype=np.int64)
            need(((o>=1)&(o<=30)&(e>=0)&(e<=o)&((e==0)|(e==o))).all(),'Invalid survival bins')
            risk=(np.uint64(1)<<o.astype(np.uint64))-np.uint64(1)
            event=np.where(e>0,np.uint64(1)<<np.maximum(e-1,0).astype(np.uint64),np.uint64(0))
            need(np.array_equal(risk,d.at_risk_bits.to_numpy(dtype=np.uint64)) and np.array_equal(event,d.event_bits.to_numpy(dtype=np.uint64)),'Hazard mask mismatch')
            np.add.at(obs,(k,o),1); np.add.at(evt,(k,e),1)
            hist=d.history_active_days.to_numpy(dtype=np.int64); need(((hist>=1)&(hist<=30)).all(),'Invalid history'); history+=np.bincount(hist,minlength=31)
            for j,h in enumerate(H):
                y=d[f'y_{h}d'].to_numpy(dtype=np.int64); mask=d[f'mask_{h}d'].to_numpy(dtype=np.int64)
                expected=np.where((e>0)&(e<=h),1,np.where(o>=h,0,-1))
                need(np.array_equal(y,expected) and np.array_equal(mask,(y>=0).astype(np.int64)),'Invalid horizon label/mask')
                np.add.at(counts,(k,np.full(t,j),y+1),1)
            label=d.y_30d.to_numpy(dtype=np.int64)
        else:
            y=d.label.to_numpy(dtype=np.int64); need(np.isin(y,[0,1]).all() and d.label_mask.eq(1).all(),'Ineligible auxiliary label')
            need((pd.to_datetime(d.day)+pd.Timedelta(days=1)).eq(cutoff).all(),'Auxiliary cutoff misaligned')
            a=d.event_count.to_numpy(dtype=np.int64); need((a>0).all(),'Invalid observed-day activity count')
            # 1,2–4,5–9,10–24,25–49,50–99,100–499,>=500
            activity+=np.bincount(np.searchsorted([2,5,10,25,50,100,500],a,side='right'),minlength=8)
            np.add.at(counts,(k,np.zeros(t,dtype=int),y+1),1); label=y
        m=pd.DataFrame({'month':cutoff.dt.strftime('%Y-%m'),'positive':(label==1).astype(int),'negative':(label==0).astype(int),'unknown':(label==-1).astype(int)})
        for month,v in m.groupby('month')[['positive','negative','unknown']].sum().iterrows():
            months[month]=months.get(month,np.zeros(3,dtype=np.int64))+v.to_numpy(dtype=np.int64)
        total+=t
    need(total>0,'No eligible training data')
    result=roster[['release','employee_key','group_id']].copy().reset_index(drop=True)
    for j,h in enumerate(H if task=='survival' else (0,)):
        for v,name in enumerate(('unknown','negative','positive')): result[f'{name}_{h}']=counts[:,j,v]
    result['rows']=counts[:,0,:].sum(axis=1)
    need(int(result.rows.sum())==total,'Aggregate count mismatch')
    if task=='survival':
        risk=np.cumsum(obs[:,::-1],axis=1)[:,::-1][:,1:]; events=evt[:,1:]
        need((events<=risk).all() and np.array_equal(events.sum(axis=1),result.positive_30.to_numpy()),'Event exposure mismatch')
        for j in range(30): result[f'risk_{j+1}']=risk[:,j]; result[f'event_{j+1}']=events[:,j]
        need(int(history.sum())==total,'History histogram mismatch')
    else: need(int(activity.sum())==total,'Activity histogram mismatch')
    return result, {'rows':total,'first_cutoff':str(low),'last_cutoff':str(high),'history_active_days_hist':history.tolist(),'aux_activity_hist':activity.tolist(),'months':{k:v.tolist() for k,v in sorted(months.items())}}
def support_stats(df,h):
    g=df.groupby('group_id',sort=False)[[f'positive_{h}',f'negative_{h}',f'unknown_{h}']].sum(); g=g.loc[g.sum(axis=1)>0]
    p,z,u=(g[f'{name}_{h}'] for name in ('positive','negative','unknown'))
    return dict(rows=int((p+z+u).sum()),positive_rows=int(p.sum()),negative_rows=int(z.sum()),unknown_rows=int(u.sum()),groups=len(g),positive_groups=int((p>0).sum()),positive_only_groups=int(((p>0)&(z==0)).sum()),negative_only_groups=int(((p==0)&(z>0)).sum()),mixed_groups=int(((p>0)&(z>0)).sum()),unknown_only_groups=int(((p==0)&(z==0)).sum()))
def effective_n(n,beta):
    need(n>0 and 0<=beta<1,'Invalid effective number input')
    return 1.0 if beta==0 else float(-np.expm1(n*np.log(beta))/(1-beta))
def normalized_weights(n0,n1,ratio,cap):
    need(n0>0 and n1>0 and ratio>0 and cap>=1,'Invalid class weights')
    ratio=float(np.clip(ratio,1/cap,cap)); w0=(n0+n1)/(n0+n1*ratio); return float(w0),float(w0*ratio)
def survival_candidates(risk,events,caps=(10,50,100)):
    risk=np.asarray(risk,dtype=np.int64); events=np.asarray(events,dtype=np.int64); neg=risk-events
    need(risk.shape==(30,) and ((events>=0)&(neg>=0)).all() and events.sum()>0 and neg.sum()>0,'Insufficient survival support')
    rows=[]
    for mode in ('STANDARD','POOLED','PER_BIN'):
        for cap in ((1,) if mode=='STANDARD' else caps):
            for j,(n0,n1) in enumerate(zip(neg,events),1):
                fallback=n0==0 or n1==0
                if mode=='STANDARD' or fallback: w0=w1=1.; reason='STANDARD' if mode=='STANDARD' else 'NO_BOTH_CLASSES_NEUTRAL'
                else:
                    a,b=(neg.sum(),events.sum()) if mode=='POOLED' else (n0,n1)
                    # Add-one smoothing applies to the weight ratio, not observed labels.
                    w0,w1=normalized_weights(int(n0),int(n1),(a+1)/(b+1),cap); reason='CAPPED_SMOOTHED_RATIO'
                rows.append(dict(candidate=f'{mode}_CAP{cap}',bin_day=j,at_risk=int(n0+n1),event_intervals=int(n1),non_event_intervals=int(n0),w_no_event=w0,w_event=w1,ratio=w1/w0,reason=reason))
    return pd.DataFrame(rows)
def sampling_candidates(df,h):
    g=df.groupby('group_id',sort=False)[['rows',f'positive_{h}']].sum(); g=g[g.rows>0]
    n=g.rows.to_numpy(dtype=float); p=g[f'positive_{h}'].to_numpy(dtype=float); pos=p>0
    need(pos.any() and (~pos).any(),'Sampling diagnostic requires both group types')
    natural=n/n.sum(); uniform=np.ones(len(n))/len(n); balanced=np.where(pos,.5/pos.sum(),.5/(~pos).sum())
    rows=[]
    for name,q in [('NATURAL_ROWS',natural),('GROUP_UNIFORM',uniform),('MIX_25_GROUP',.75*natural+.25*uniform),('MIX_25_POSITIVE_GROUP',.75*natural+.25*balanced),('MIX_50_POSITIVE_GROUP',.5*natural+.5*balanced)]:
        need(np.isclose(q.sum(),1) and (q>0).all(),'Invalid sampling probabilities')
        # Group selection q, then uniform intact eligible sample within group.
        importance=natural/q
        rows.append(dict(candidate=name,groups=len(g),positive_groups=int(pos.sum()),expected_positive_row_fraction=float(np.sum(q*p/n)),expected_positive_group_fraction=float(q[pos].sum()),group_draw_ess=float(1/np.sum(q*q)),importance_ess_fraction=float(1/np.sum(q*importance**2)),max_importance_weight=float(importance.max()),min_importance_weight=float(importance.min())))
    return pd.DataFrame(rows)
