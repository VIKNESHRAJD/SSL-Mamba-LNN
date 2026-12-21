import torch
from torch import nn
from torch.nn import functional as F

HORIZONS=(1,7,30)
class MultiTaskForecast(nn.Module):
    def __init__(self,backbone,hazard_prior,aux_prior):
        super().__init__()
        self.backbone=backbone
        self.survival_head=nn.Linear(192,30)
        self.auxiliary_head=nn.Linear(192,1)
        hp=torch.as_tensor(hazard_prior,dtype=torch.float32)
        ap=torch.as_tensor(aux_prior,dtype=torch.float32).reshape(1)
        if hp.shape!=(30,) or not ((hp>0)&(hp<1)).all() or not ((ap>0)&(ap<1)).all():
            raise ValueError('Invalid natural TRAIN prior')
        with torch.no_grad():
            nn.init.xavier_uniform_(self.survival_head.weight,gain=.01)
            nn.init.xavier_uniform_(self.auxiliary_head.weight,gain=.01)
            self.survival_head.bias.copy_(torch.logit(hp))
            self.auxiliary_head.bias.copy_(torch.logit(ap))
    def forward(self,d,s,v,seconds,task,mode='adaptive'):
        # Deliberately require an explicit task. An auxiliary-only row never
        # implicitly enters the survival loss.
        if task not in ('survival','auxiliary'): raise ValueError('Specify separate task')
        z=self.backbone(d,s,v,seconds,mode=mode)
        return self.survival_head(z) if task=='survival' else self.auxiliary_head(z).squeeze(-1)

def risk_curves(logits):
    if logits.ndim!=2 or logits.shape[1]!=30: raise ValueError('Expected [B,30] daily hazard logits')
    x=logits.float() if logits.dtype in (torch.float16,torch.bfloat16) else logits
    log_survival=F.logsigmoid(-x).cumsum(dim=1)
    risk=-torch.expm1(log_survival)
    return torch.sigmoid(x),torch.exp(log_survival),risk,risk[:,[0,6,29]]

def survival_terms(logits,event,risk,weights):
    if logits.ndim!=2 or logits.shape[1]!=30 or event.shape!=logits.shape or risk.shape!=logits.shape:
        raise ValueError('Expected aligned [B,30] survival tensors')
    if event.dtype!=torch.bool or risk.dtype!=torch.bool: raise ValueError('Expected boolean masks')
    if (event & ~risk).any() or not risk[:,0].all() or (risk[:,1:] & ~risk[:,:-1]).any() or (event.sum(1)>1).any() or (event[:,:-1] & risk[:,1:]).any():
        raise ValueError('Invalid observed risk/event intervals')
    x=logits.float() if logits.dtype in (torch.float16,torch.bfloat16) else logits
    w=torch.as_tensor(weights,device=x.device,dtype=x.dtype)
    if w.shape!=(30,2) or not torch.isfinite(w).all() or not (w>0).all(): raise ValueError('Invalid hazard weights')
    clean=torch.where(risk,x,torch.zeros_like(x))
    terms=F.binary_cross_entropy_with_logits(clean,event.to(x.dtype),reduction='none')
    scale=torch.where(event,w[:,1],w[:,0])
    return torch.where(risk,terms*scale,torch.zeros_like(terms))

def importance_ratio(row_terms,importance):
    if importance is None: return torch.ones_like(row_terms)
    w=torch.as_tensor(importance,device=row_terms.device,dtype=row_terms.dtype)
    if w.shape!=row_terms.shape or not torch.isfinite(w).all() or not (w>0).all(): raise ValueError('Invalid importance ratio')
    return w

def survival_loss(logits,event,risk,weights,mean_exposure,importance=None):
    if not 0<mean_exposure<=30: raise ValueError('Invalid fixed TRAIN exposure')
    per_row=survival_terms(logits,event,risk,weights).sum(1)
    return (importance_ratio(per_row,importance)*per_row).mean()/mean_exposure

def auxiliary_terms(logits,labels,mask,weights,gamma):
    if logits.ndim!=1 or labels.shape!=logits.shape or mask.shape!=logits.shape or mask.dtype!=torch.bool:
        raise ValueError('Expected aligned auxiliary vectors and boolean mask')
    if gamma not in (0,1,2) or ((labels[mask]!=0)&(labels[mask]!=1)).any(): raise ValueError('Invalid focal gamma or eligible labels')
    x=logits.float() if logits.dtype in (torch.float16,torch.bfloat16) else logits
    w=torch.as_tensor(weights,device=x.device,dtype=x.dtype)
    if w.shape!=(2,) or not torch.isfinite(w).all() or not (w>0).all(): raise ValueError('Invalid auxiliary weights')
    clean=torch.where(mask,x,torch.zeros_like(x)); y=torch.where(mask,labels,torch.zeros_like(labels)).to(x.dtype)
    bce=F.binary_cross_entropy_with_logits(clean,y,reduction='none')
    mod=torch.ones_like(bce) if gamma==0 else (-torch.expm1(-bce)).pow(gamma)
    terms=w[y.long()]*mod*bce
    return torch.where(mask,terms,torch.zeros_like(terms))

def auxiliary_loss(logits,labels,mask,weights,gamma,importance=None):
    # Phase 5 natural-row denominator applies to an eligible-only draw stream.
    # Unknown labels can be mask-tested using auxiliary_terms, but never sampled here.
    if not mask.all(): raise ValueError('Auxiliary estimator requires eligible-only draws')
    per_row=auxiliary_terms(logits,labels,mask,weights,gamma)
    return (importance_ratio(per_row,importance)*per_row).mean()
