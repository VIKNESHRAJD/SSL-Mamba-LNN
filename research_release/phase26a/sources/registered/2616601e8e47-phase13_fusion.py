import torch
from torch import nn

class AdaptiveFusion(nn.Module):
    width=192
    modes=('adaptive','equal','daily_only','session_only')

    def __init__(self,width=192):
        super().__init__()
        if width!=192: raise ValueError('width must be 192')
        self.daily_projection=nn.Sequential(nn.Linear(width,width),nn.LayerNorm(width))
        self.session_projection=nn.Sequential(nn.Linear(width,width),nn.LayerNorm(width))
        self.gate=nn.Linear(2*width,width)
        nn.init.xavier_uniform_(self.gate.weight,gain=0.10)
        nn.init.zeros_(self.gate.bias)

    def forward(self,daily,session,available,mode='adaptive',return_gate=False):
        if daily.ndim!=2 or daily.shape[-1]!=self.width or session.shape!=daily.shape:
            raise ValueError('Expected two [B,192] embeddings')
        if available.shape!=(daily.shape[0],2) or available.dtype!=torch.bool:
            raise ValueError('Expected boolean [B,2] availability')
        if mode not in self.modes: raise ValueError('Unknown fusion mode')
        d_ok,s_ok=available[:,0:1],available[:,1:2]
        if mode=='daily_only': s_ok=torch.zeros_like(s_ok)
        if mode=='session_only': d_ok=torch.zeros_like(d_ok)
        dp=self.daily_projection(torch.where(d_ok,daily,torch.zeros_like(daily)))
        sp=self.session_projection(torch.where(s_ok,session,torch.zeros_like(session)))
        dp=torch.where(d_ok,dp,torch.zeros_like(dp))
        sp=torch.where(s_ok,sp,torch.zeros_like(sp))
        both=d_ok & s_ok
        if mode=='adaptive':
            alpha=torch.sigmoid(self.gate(torch.cat([dp,sp],dim=-1)))
        else:
            alpha=torch.full_like(dp,0.5)
        # Fallback for missing branches; both absent produces zero.
        alpha=torch.where(both,alpha,d_ok.to(dp.dtype).expand_as(dp))
        fused=alpha*dp+(1-alpha)*sp
        return (fused,alpha) if return_gate else fused

class DualEncoderFusion(nn.Module):
    def __init__(self,daily,session):
        super().__init__()
        self.daily=daily
        self.session=session
        self.fusion=AdaptiveFusion()

    def encode(self,d,s,valid,seconds):
        # Day activity flag is the existing Phase 10 channel 22.
        d_ok=(d[:,:,22]>0).any(1)
        s_ok=valid.any(1)
        ed=self.daily(d)
        es=self.session(s,valid,seconds)
        return ed,es,torch.stack([d_ok,s_ok],dim=1)

    def forward(self,d,s,valid,seconds,mode='adaptive',return_gate=False):
        ed,es,available=self.encode(d,s,valid,seconds)
        return self.fusion(ed,es,available,mode=mode,return_gate=return_gate)
