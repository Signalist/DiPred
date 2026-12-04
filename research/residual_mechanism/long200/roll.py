"""Label-free rollout. Each next backbone history is made from actually issued frames."""
import torch
from research.simpleres_regression.model import delta
from research.structured_residual.core import correction
from .model import LongHead
from .data import LONG


def load_head(kind,seed,training="own",last=False):
    tag="last" if last else "selected"
    state=torch.load(LONG/f"{kind}-{training}-{seed}-{tag}.pt",map_location="cuda")
    head=LongHead(kind).cuda().eval()
    head.load_state_dict(state["model"])
    return head,state["step"]


@torch.no_grad()
def iter_issued(native,h0,spec=None,head=None,stride=20,shared=False,edit=None,old=None):
    if h0.shape[1:]!=(2,20,32,64) or stride not in (1,20):
        raise ValueError("Require exactly 20 observed frames and stride 1 or 20")
    h=h0
    for t in range(0,200,stride):
        b=native(h.contiguous())
        if old is not None:
            om,mu,sd=old
            f=b+correction(om,h0,h,b,mu,sd)
        elif spec is None:
            f=b
        else:
            m,k,mu,sd=spec
            f=b+delta(m,k,h,b,mu,sd)
        free=structured=torch.zeros_like(f)
        if head is not None:
            age=b.new_full((len(b),),min(t/180,1.))
            free,structured=head(h0,h,b,f,age,mu,sd,edit)
        p=f+free+structured
        yield h,b,f,p
        emitted=b if shared else p
        h=emitted if stride==20 else torch.cat([h[:,:,1:],emitted[:,:,:1]],2)


@torch.no_grad()
def rollout(native,h0,spec=None,head=None,stride=20,shared=False,edit=None,old=None):
    out=[]
    for fields in iter_issued(native,h0,spec,head,stride,shared,edit,old):
        # Stride one keeps the oldest history frame only in this diagnostic slot.
        out.append(fields if stride==20 else tuple(v[:,:,:1].clone() for v in fields))
    if stride==20:
        return tuple(torch.stack(x,1) for x in zip(*out))
    return tuple(torch.cat(x,2).unflatten(2,(10,20)).transpose(1,2) for x in zip(*out))


@torch.no_grad()
def collect(native,h0,spec=None,head=None,**kwargs):
    size=24 if kwargs.get("stride",20)==1 else 12
    pieces=[rollout(native,x,spec,head,**kwargs) for x in h0.split(size)]
    return tuple(torch.cat(x) for x in zip(*pieces))
