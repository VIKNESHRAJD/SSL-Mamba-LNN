"""Phase 10, fixed 30-day Mamba-2 configuration, ordinary PyTorch operators.
Architecture reference: Gu & Dao (2024), https://arxiv.org/abs/2405.21060
Parameter layout follows state-spaces/mamba v2.3.1, modules/mamba2.py.
This local implementation uses the single-block SSD identity, not the Triton kernels.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
from ncps.torch.cfc_cell import CfCCell

class GatedRMS(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(128))

    def forward(self, y, z):
        u = y * F.silu(z)
        return self.weight * u * torch.rsqrt(u.square().mean(-1, keepdim=True) + 1e-5)

class TorchMamba2(nn.Module):
    """64 channels, expansion 2, four 32-wide heads, shared B/C, state size 64."""
    def __init__(self):
        super().__init__()
        self.in_proj = nn.Linear(64, 128 + 256 + 4, bias=False)
        self.conv1d = nn.Conv1d(256, 256, 4, padding=3, groups=256)
        dt = (torch.rand(4) * (math.log(.1) - math.log(.001)) + math.log(.001)).exp()
        self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))
        self.A_log = nn.Parameter(torch.empty(4).uniform_(1,16).log())
        self.D = nn.Parameter(torch.ones(4))
        self.norm = GatedRMS()
        self.out_proj = nn.Linear(128, 64, bias=False)

    def forward(self, h):
        n, t, _ = h.shape
        if not 1 <= t <= 32:
            raise ValueError("Single-block SSD expects 1 to 32 days")
        z, features, raw = self.in_proj(h).split([128,256,4], dim=-1)
        conv = self.conv1d(features.transpose(1,2))[:,:,:t].transpose(1,2)
        x, b, c = F.silu(conv).split([128,64,64], dim=-1)
        x = x.reshape(n,t,4,32).transpose(1,2)
        dt = F.softplus(raw + self.dt_bias).transpose(1,2)
        log_decay = -self.A_log.exp()[None,:,None] * dt
        # Entry (i,j) accumulates decay from j+1 through i. Mask future
        # entries before exponentiation, so no overflowing upper triangle.
        row = torch.arange(t, device=h.device)
        past = row[:,None] > row[None,:]
        total = (log_decay.unsqueeze(-1) * past).cumsum(dim=-2)
        decay = total.masked_fill(row[:,None] < row[None,:], -torch.inf).exp()
        scores = (c @ b.transpose(-2,-1)).unsqueeze(1) * decay
        y = scores @ (dt.unsqueeze(-1) * x) + self.D[None,:,None,None] * x
        return self.out_proj(self.norm(y.transpose(1,2).reshape(n,t,128), z))

WIDTH=64
class DailyEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.input=nn.Linear(29,WIDTH); self.norms=nn.ModuleList([nn.LayerNorm(WIDTH) for _ in range(2)]); self.blocks=nn.ModuleList([TorchMamba2() for _ in range(2)]); self.out=nn.LayerNorm(WIDTH)
    def forward(self,x):
        h=self.input(x)
        for norm,block in zip(self.norms,self.blocks): h=h+block(norm(h))
        return self.out(h)
class SessionEncoder(nn.Module):
    def __init__(self):
        super().__init__(); self.input=nn.Linear(28,WIDTH); self.cell=CfCCell(WIDTH,WIDTH,mode='default',backbone_units=64,backbone_layers=1); self.out=nn.LayerNorm(WIDTH)
    def forward(self,x,valid,seconds):
        # Explicit column-shaped timespans avoid broadcasting issues; hours, not seconds.
        z=self.input(x); h=z.new_zeros((len(z),WIDTH)); states=[]
        for t in range(z.shape[1]):
            _,nh=self.cell(z[:,t],h,(seconds[:,t:t+1]/3600).clamp(0,720)); h=torch.where(valid[:,t:t+1],nh,h); states.append(torch.where(valid[:,t:t+1],h,torch.zeros_like(h)))
        return self.out(torch.stack(states,1))*valid.unsqueeze(-1)
class SSLModel(nn.Module):
    def __init__(self):
        super().__init__(); self.daily=DailyEncoder(); self.session=SessionEncoder(); self.daily_head=nn.Linear(WIDTH,11); self.session_head=nn.Linear(WIDTH,10)
    def forward(self,d,s,valid,seconds):
        return self.daily_head(self.daily(d)),self.session_head(self.session(s,valid,seconds))
def clean_inputs(d,s):
    # Same exact encoders in Phases 11–12: corruption channel is zero for inference.
    return torch.cat((d,torch.zeros_like(d[...,:1])),-1),torch.cat((s,torch.zeros_like(s[...,:1])),-1)
