import torch
from torch import nn

class MultiScaleDaily(nn.Module):
    """Pass a verified Phase 10 DailyEncoder to the constructor."""
    scales=(1,7,30)
    width=192
    def __init__(self, daily):
        super().__init__()
        self.daily=daily

    def states(self,x):
        if x.ndim!=3 or x.shape[1:]!=(30,28):
            raise ValueError("Expected [batch,30,28] clean calendar features")
        clean=torch.cat((x,torch.zeros_like(x[...,:1])),dim=-1)
        return self.daily(clean)

    def forward(self,x):
        h=self.states(x)
        return torch.cat([h[:,-d:].mean(dim=1) for d in self.scales],dim=-1)
