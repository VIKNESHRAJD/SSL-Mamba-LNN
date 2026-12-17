import torch
from torch import nn
from torch.nn import functional as F
WIDTH=48
MEAN_EXPOSURE=22933297/790107
class TCNBlock(nn.Module):
    def __init__(self,h,d):
        super().__init__(); self.d=d; self.conv=nn.Conv1d(h,h,2,dilation=d); self.norm=nn.LayerNorm(h)
    def forward(self,x,mask):
        z=self.conv(F.pad(x.transpose(1,2),(self.d,0))).transpose(1,2)
        return self.norm(x+F.gelu(z))*mask.unsqueeze(-1)
class Encoder(nn.Module):
    def __init__(self,arch,inp,h,length):
        super().__init__(); self.arch=arch; self.proj=nn.Linear(inp,h); self.pos=nn.Parameter(torch.zeros(1,length,h)); nn.init.normal_(self.pos,std=.02)
        if arch=='LSTM': self.net=nn.LSTM(h,h,batch_first=True)
        elif arch=='GRU': self.net=nn.GRU(h,h,batch_first=True)
        elif arch=='TCN': self.net=nn.ModuleList([TCNBlock(h,2**i) for i in range(6)])
        elif arch=='TRANSFORMER': self.net=nn.TransformerEncoder(nn.TransformerEncoderLayer(h,4,2*h,dropout=.1,batch_first=True,norm_first=False),num_layers=2,enable_nested_tensor=False)
        else: raise ValueError(arch)
    def forward(self,x,mask):
        z=(self.proj(x)+self.pos[:,:x.shape[1]])*mask.unsqueeze(-1)
        # Sessions packed at front; trailing padding cannot affect last valid RNN state.
        if self.arch in ('LSTM','GRU'): z,_=self.net(z)
        elif self.arch=='TCN':
            for block in self.net: z=block(z,mask)
        else: z=self.net(z,src_key_padding_mask=~mask)
        i=mask.sum(1)-1; return z[torch.arange(len(z),device=z.device),i]
class Baseline(nn.Module):
    def __init__(self,arch,width=WIDTH):
        super().__init__(); self.daily=Encoder(arch,28,width,30); self.session=Encoder(arch,27,width,64); self.fuse=nn.Sequential(nn.Linear(2*width,width),nn.LayerNorm(width),nn.GELU(),nn.Dropout(.1)); self.hazard=nn.Linear(width,30); self.aux=nn.Linear(width,1)
    def forward(self,d,s,m):
        dmask=torch.ones(d.shape[:2],dtype=torch.bool,device=d.device)
        z=self.fuse(torch.cat([self.daily(d,dmask),self.session(s,m)],dim=1)); return self.hazard(z),self.aux(z).squeeze(-1)
def risk_from_logits(h): return -torch.expm1(torch.cumsum(-F.softplus(h),dim=1))[:,[0,6,29]]
MEAN_EXPOSURE=22933297/790107
def task_loss(h,a,y,m,t):
    if t=='survival': return (F.binary_cross_entropy_with_logits(h,y,reduction='none')*m).sum()/(len(y)*MEAN_EXPOSURE)
    return F.binary_cross_entropy_with_logits(a,y)
