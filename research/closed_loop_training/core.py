"""Training-only input gradients through the released native and CORR endpoint."""
import hashlib
import json
import os
from pathlib import Path
import numpy as np
import torch
from research.physical_state.data import Bases, read_cases, read_window, OUT as PRIOR
from research.predictive_coupling.model import Projection, inputs, UNIT, RANK
from research.predictive_coupling.fit import tapes

HERE=Path(__file__).resolve().parent
OUT=Path(os.environ.get('DIPRED_CLOSED_LOOP_OUT', HERE/'results')).resolve()
OUT.mkdir(parents=True,exist_ok=True)
ROOT=HERE.parents[1]
PILOT=[0,4,7,13,16,19,26,31,34,38]
ROLES=('selection','locked12','historical22','cylinder7','extra26')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def cases(role):
    if role!='extra26':
        return read_cases(role)
    rows=json.loads((PRIOR/'extra-identities.json').read_text())['cases']
    uv=[]
    for row in rows:
        parts,_=read_window(row,[row['start']+40*i for i in range(5)])
        v=torch.cat(list(parts),1).contiguous()
        assert hashlib.sha256(v.numpy().tobytes()).hexdigest()==row['sha256']
        uv.append(v)
    return torch.stack(uv),rows

def module_hash(*modules):
    d=hashlib.sha256()
    for m in modules:
        for name,x in m.state_dict().items():
            d.update(name.encode());d.update(x.cpu().contiguous().numpy().tobytes())
    return d.hexdigest()

class Endpoints:
    def __init__(self):
        self.base=Bases()
        self.n=self.base.e.native.eval().requires_grad_(False)
        self.corr=self.base.e.corr.eval().requires_grad_(False)
        self.calls=0

    def fields(self,anchor,initial,h,j):
        self.calls+=len(h)
        if anchor=='corr':
            # Execute the actual deployed sampler body, bypassing only the no_grad
            # decorator; preserve seed, signed zero, all four denoising calls and scaling.
            normal=(h.contiguous()-self.n.mean)/self.n.std
            sampler=self.n.predictor
            clean=type(sampler).rollout.__wrapped__(sampler,normal,seed=500000,sign=0)
            b=clean*self.n.std+self.n.mean
            return b,b+self.corr(initial,h,b,j*20)
        if anchor!='affine':
            raise ValueError(anchor)
        if torch.is_grad_enabled() and h.requires_grad:
            raise ValueError('affine_mask has a tree and detached reverse-gradient features')
        b=self.n(h.contiguous())
        return b,self.base.issue('affine_mask',initial,h,j)

class Corrector(Projection):
    def __init__(self,kind,no_action=False,spatial=False):
        super().__init__(kind)
        self.no_action=no_action
        self.spatial=spatial
        if spatial:
            # Same 32x32 learned matrix as the pointwise layer; neighbors enter by
            # interleaving the four nearest-neighbor channel groups before mixing.
            self.offsets=((0,-1),(0,1),(-1,0),(1,0))

    def maps_field(self,c):
        if not self.spatial:
            return self.maps(c)
        v=self.features[:2](c).reshape(-1,32,64,32)
        parts=[torch.roll(a,s,(1,2)) for a,s in zip(v.chunk(4,-1),self.offsets)]
        v=self.features[2:](torch.cat(parts,-1).reshape(-1,32))
        bias,d,g=self.output(v).split([40,40*RANK,40*RANK],1)
        bias=bias.reshape(-1,2,20)
        g=g.reshape(-1,2,20,RANK)
        return (bias-bias.mean(2,keepdim=True)).flatten(1),d.reshape(-1,40,RANK),(g-g.mean(2,keepdim=True)).flatten(1,2)

    def field(self,h,r,b,s,j,ablate=False,details=False):
        c,x=inputs(h,b,s,r,j)
        bias,d,g=self.maps_field(c)
        dt=d.transpose(1,2)
        if self.arm=='inverse':
            k=torch.linalg.solve(dt@d+torch.eye(RANK,device=d.device),dt)
        else:
            k=dt
        # ||GK||_F^2=tr(G'G KK'). Both factorizations get the same trainable
        # readout amplitude law and the same hard bound in physical field units.
        gram_g=g.transpose(1,2)@g
        size=((gram_g*(k@k.transpose(1,2))).sum((1,2)).clamp_min(1e-14)).sqrt()
        gain=.5*torch.tanh(g.square().sum((1,2)).clamp_min(1e-14).sqrt()/2)
        if self.arm=='raw':
            # Match the nominal gain of orthonormal initial dictionaries, then
            # let the field gain change freely during supervised training.
            gain=size*(.25*np.tanh(1.))
        z=k@x.unsqueeze(2)
        direction=(g@z).squeeze(2)*(gain/size)[:,None]
        if self.no_action or ablate:
            direction=direction*0
        delta=UNIT*(bias+direction).reshape(len(h),32,64,2,20).permute(0,3,4,1,2)
        if details:
            return s+delta,gain,torch.linalg.matrix_norm((g[::64]@k[::64])*(gain/size)[::64,None,None],ord=2)
        return s+delta

def network(kind,seed,no_action=False,spatial=False):
    torch.manual_seed(seed)
    return Corrector(kind,no_action,spatial).cuda()

def step(ep,model,anchor,x,h,r,j,ablate=False):
    b,s=ep.fields(anchor,x,h,j)
    p=model.field(h,r,b,s,j,ablate) if model else s
    return p,b,s

@torch.no_grad()
def reference_tape(ep,seq,anchor):
    parts=[]
    for uv in seq.split(4):
        h=x=uv[:,:,:20].cuda().contiguous()
        fields=[]
        for j in range(9):
            b,s=ep.fields(anchor,x,h,j)
            fields.append(torch.stack((b,s),1).cpu())
            h=s
        parts.append(torch.stack(fields,1))
    return torch.cat(parts)
