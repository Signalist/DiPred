"""Lead-local initialization variants with the same trainable parameters."""

import torch
from torch.nn import functional as F

from fresh_state import FreshResidual
from local_corrector import expand


ROUTES={
    "global_raw":("global","raw"),
    "local_raw":("local","raw"),
    "prefix_raw":("prefix","raw"),
    "causal_prefix_raw":("causal","raw"),
    "prefix_fresh":("prefix","fresh"),
}


class BoundaryReadout(FreshResidual):
    def forward(self,query,anchor,scale,route):
        if route=="global":
            return super().forward(query,anchor,scale,False)
        if route=="causal":
            kernel=self.encode[0]
            e=F.conv3d(F.pad(query,(0,0,0,0,2,0)),kernel.weight,kernel.bias,padding=(0,1,1))
            encoding=self.encode[1](e)
        else:
            encoding=self.encode(query)
        time=encoding.shape[2]
        if route=="local":
            history=encoding
        else:
            horizon=torch.arange(1,time+1,device=query.device,dtype=query.dtype).view(1,1,time,1,1)
            history=encoding.cumsum(2)/horizon
        initial=self.initial(history.transpose(1,2).flatten(0,1))
        signal=encoding.transpose(1,2).flatten(0,1)
        state=self.update(torch.cat((signal,initial),1)).unflatten(0,(len(query),time)).transpose(1,2)
        change=expand(self.decode(torch.cat((encoding,state),1)))*scale
        return anchor+change,state


@torch.no_grad()
def issue(model,query,anchor,scale,route):
    batches=zip(query.split(12),anchor.split(12),scale.split(12))
    return torch.cat([model(q,a,s,route)[0].cpu() for q,a,s in batches])
