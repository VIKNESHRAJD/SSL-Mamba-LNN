import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize

def scores(p):
    p=np.asarray(p,dtype=float)
    if not (np.isfinite(p).all() and ((p>=0)&(p<=1)).all()):
        raise ValueError('Invalid probability')
    return logit(np.clip(p,1e-12,1-1e-12))

def fit(p,y):
    y=np.asarray(y)
    x=scores(p)
    if x.shape!=y.shape or not np.isin(y,[-1,0,1]).all():
        raise ValueError('Invalid outcome mask')
    keep=y>=0
    x,y=x[keep],y[keep].astype(float)
    if np.unique(y).size!=2:
        raise ValueError('Insufficient calibration classes')
    def objective(v):
        a,b=v
        z=a*x+b
        residual=expit(z)-y
        return np.logaddexp(0,(1-2*y)*z).mean(), np.array([(residual*x).mean(),residual.mean()])
    opt=minimize(objective,[1.,0.],method='L-BFGS-B',jac=True,bounds=[(.01,10.),(-40.,40.)],options=dict(gtol=1e-10,ftol=1e-14,maxiter=400))
    if not opt.success or not np.isfinite(opt.fun) or opt.fun>objective([1,0])[0]+1e-9:
        raise ValueError(str(opt.message))
    a,b=map(float,opt.x)
    return dict(slope=a,intercept=b,at_boundary=bool(a<=.010001 or a>=9.99999 or abs(b)>=39.9999))

def apply(p,params):
    a,b=params['slope'],params['intercept']
    if not (0<a<=10 and abs(b)<=40):
        raise ValueError('Invalid calibration map')
    return expit(a*scores(p)+b)
