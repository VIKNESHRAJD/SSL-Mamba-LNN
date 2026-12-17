"""Phase 6 TRAIN-only feature extraction. No labels or identity fields are predictors."""
import numpy as np
import pandas as pd

MODS=('logon','device','file','http','email')
DAY=86_400_000_000_000
DAILY_FEATURES=tuple(f'n_{m}' for m in MODS)+('n_total','n_offhours','n_blocks','n_sessions','first_minute','last_minute')
SESSION_FEATURES=tuple(f'n_{m}' for m in MODS)+('n_total','n_offhours','duration_minutes','start_minute','gap_minutes')
LENGTHS={'daily':30,'session':64}
FEATURES={'daily':DAILY_FEATURES,'session':SESSION_FEATURES}

def need(ok,msg):
    if not bool(ok): raise ValueError(msg)
def ns(x): return pd.to_datetime(x).to_numpy(dtype='datetime64[ns]').astype(np.int64)
def minute_of_day(x): return (ns(x)%DAY)/60_000_000_000

def make_indices(daily,sessions,targets,task):
    """Sorted contiguous source row offsets; stop exclusive, windows never cross employees."""
    need(task in ('survival','auxiliary'),'Unknown task')
    t=targets.sort_values(['employee_key','cutoff']).reset_index(drop=True)
    need(not t.duplicated(['employee_key','cutoff']).any(),'Duplicate target key')
    dgroups=daily.groupby('employee_key',sort=False).indices
    sgroups=sessions.groupby('employee_key',sort=False).indices
    parts=[]
    for key,g in t.groupby('employee_key',sort=False):
        d=np.asarray(dgroups.get(key,[]),dtype=np.int64); s=np.asarray(sgroups.get(key,[]),dtype=np.int64)
        need(len(d)>0 and len(s)>0 and np.all(np.diff(d)==1) and np.all(np.diff(s)==1),'Invalid feature group')
        day=ns(daily.iloc[d].day); first=ns(sessions.iloc[s].first_event); last=ns(sessions.iloc[s].last_event)
        need(np.all(np.diff(day)>0) and np.all(np.diff(first)>0) and np.all(np.diff(last)>0),'Feature order invalid')
        c=ns(g.cutoff); need(np.all(c%DAY==0),'Expected midnight cutoff')
        begin=c-30*DAY
        dlo=np.searchsorted(day,begin,'left'); dhi=np.searchsorted(day,c,'left')
        shi=np.searchsorted(last,c,'left'); slo=np.maximum(np.searchsorted(first,begin,'left'),shi-64)
        need(np.all(dhi>dlo) and np.all(shi>slo),'Empty history; do not silently drop targets')
        if task=='survival': need(np.array_equal(dhi-dlo,g.history_active_days.to_numpy()),'History count changed')
        else:
            need(np.array_equal(day[dhi-1],c-DAY),'Missing completed auxiliary day')
        parts.append(pd.DataFrame({'employee_key':key,'cutoff':g.cutoff.to_numpy(), 'daily_start':d[0]+dlo,'daily_stop':d[0]+dhi,'session_start':s[0]+slo,'session_stop':s[0]+shi}))
    return pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=['employee_key','cutoff','daily_start','daily_stop','session_start','session_stop'])

def used_rows(n,indices,start,stop):
    diff=np.zeros(n+1,dtype=np.int64)
    for ix in indices:
        lo=ix[start].to_numpy(np.int64); hi=ix[stop].to_numpy(np.int64)
        need(np.all((lo>=0)&(hi<=n)&(lo<hi)),'Invalid range')
        np.add.at(diff,lo,1); np.add.at(diff,hi,-1)
    return np.cumsum(diff[:-1])>0

def values_and_masks(frame,kind):
    cols=FEATURES[kind]
    x=frame.loc[:,list(cols)].to_numpy(dtype=np.float64)
    mask=np.isfinite(x)
    need(np.all(x[mask]>=0),'Negative raw feature')
    # Missing gap for first recorded session is not a zero gap.
    if kind=='daily': need(mask.all(),'Unexpected missing active-day feature')
    else: need(mask[:,:-1].all(),'Unexpected missing session feature')
    return np.log1p(np.where(mask,x,0)),mask

def fit_scaler(frames,kind):
    n=np.zeros(len(FEATURES[kind]),dtype=np.int64); total=np.zeros(len(n)); ss=np.zeros(len(n))
    for frame in frames:
        x,m=values_and_masks(frame,kind); n+=m.sum(0); total+=(x*m).sum(0); ss+=(x*x*m).sum(0)
    need((n>0).all(),'No training evidence for feature')
    mu=total/n; sd=np.sqrt(np.maximum(ss/n-mu**2,0)); constant=sd<1e-8; sd[constant]=1
    return {'features':list(FEATURES[kind]),'transform':'log1p_then_standardize','count':n.tolist(),'mean':mu.tolist(),'scale':sd.tolist(),'constant':constant.tolist()}

def scaled(frame,kind,stats):
    need(stats['features']==list(FEATURES[kind]),'Feature order mismatch')
    x,m=values_and_masks(frame,kind)
    x=np.where(m,(x-np.asarray(stats['mean']))/np.asarray(stats['scale']),0).astype(np.float32)
    need(np.isfinite(x).all(),'Nonfinite scaled values')
    return x,m

def window(daily,session,index,scaler):
    """Build one sample on demand; no full tensor materialisation. Keys/offsets stay metadata."""
    d=daily.iloc[int(index.daily_start):int(index.daily_stop)]
    s=session.iloc[int(index.session_start):int(index.session_stop)]
    c=pd.Timestamp(index.cutoff).value
    need(len(d)>0 and len(s)>0 and (d.employee_key==index.employee_key).all() and (s.employee_key==index.employee_key).all(),'Cross-employee history')
    days=(ns(d.day)-(c-30*DAY))//DAY
    need(np.all((days>=0)&(days<30)) and len(np.unique(days))==len(days),'Daily cutoff violation')
    need(len(s)<=64 and (ns(s.first_event)>=c-30*DAY).all() and (ns(s.last_event)<c).all(),'Session cutoff violation')
    dv,dm=scaled(d,'daily',scaler['daily']); sv,sm=scaled(s,'session',scaler['session'])
    # The preceding session may lie outside this retained history; hide its gap.
    sv[0,-1]=0; sm[0,-1]=False
    dx=np.zeros((30,len(DAILY_FEATURES)),np.float32); dx[days]=dv
    dmask=np.zeros(dx.shape,bool); dmask[days]=dm; dactive=np.zeros(30,bool); dactive[days]=True
    sx=np.zeros((64,len(SESSION_FEATURES)),np.float32); sx[-len(s):]=sv
    smask=np.zeros(sx.shape,bool); smask[-len(s):]=sm; sactive=np.zeros(64,bool); sactive[-len(s):]=True
    # Source availability is not proof of continuous coverage. Observed modality activity is separately recorded.
    dmod=np.zeros((30,5),bool); dmod[days]=d[[f'n_{m}' for m in MODS]].to_numpy()>0
    smod=np.zeros((64,5),bool); smod[-len(s):]=s[[f'n_{m}' for m in MODS]].to_numpy()>0
    # CfC elapsed time is unscaled seconds since previous retained session start, not a z-score.
    delta=np.zeros(64,np.float32); delta_mask=np.zeros(64,bool)
    if len(s)>1:
        delta[-len(s)+1:]=np.diff(ns(s.first_event))/1e9; delta_mask[-len(s)+1:]=True
    return {'daily_x':dx,'daily_feature_mask':dmask,'daily_activity_mask':dactive,'daily_modality_activity':dmod,'session_x':sx,'session_feature_mask':smask,'session_padding_mask':sactive,'session_modality_activity':smod,'session_delta_seconds':delta,'session_delta_mask':delta_mask,'source_present_mask':np.ones(5,bool)}
