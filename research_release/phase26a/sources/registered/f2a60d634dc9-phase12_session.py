"""Phase 12 pooling wrapper for the accepted Phase 10 SessionEncoder."""
import torch
from torch import nn

class MultiScaleSession(nn.Module):
    scales=(1,8,64)
    width=192

    def __init__(self, session):
        super().__init__()
        self.session=session

    def states(self,x,valid,seconds):
        if x.ndim!=3 or x.shape[1:]!=(64,27) or valid.shape!=x.shape[:2] or seconds.shape!=valid.shape or valid.dtype!=torch.bool:
            raise ValueError("Expected [B,64,27], boolean [B,64], seconds [B,64]")
        # Preserve original input contract and suppress padded values before CfC.
        x=torch.where(valid.unsqueeze(-1),x,torch.zeros_like(x))
        seconds=torch.where(valid,seconds,torch.zeros_like(seconds))
        clean=torch.cat((x,torch.zeros_like(x[...,:1])),dim=-1)
        return self.session(clean,valid,seconds)

    def forward(self,x,valid,seconds):
        h=self.states(x,valid,seconds)
        # Backward rank among valid sessions. Padding never contributes.
        rank=valid.flip(1).long().cumsum(1).flip(1)
        chunks=[]
        for d in self.scales:
            mask=valid & (rank<=d)
            pooled=(h*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
            chunks.append(pooled)
        return torch.cat(chunks,dim=-1)
