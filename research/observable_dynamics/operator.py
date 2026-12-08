"""Learned residual operators on relative velocities and local spatial neighborhoods."""
import torch
import torch.nn.functional as F
from .common import Forecast, WEIGHTS


def bins(x):
    return x.unflatten(2,(5,4)).mean(3).flatten(1,2)


def neighbors(x,distance):
    h,w=x.shape[-2:]
    p=F.pad(x,(distance,)*4,mode="replicate")
    return [p[:,:,distance+dy:distance+dy+h,distance+dx:distance+dx+w]-x
            for dy,dx in [(0,-distance),(0,distance),(-distance,0),(distance,0)]]


def design(arm,h,b,s,initial,prev,free):
    a=h[:,:,-1:]
    track=torch.cat([bins(h-a),bins(s-a),bins(s-b)],1)
    anchor=initial.mean(2)-a.squeeze(2)
    memory=prev.mean(2)
    context=torch.cat([h.mean(2),h.std(2,unbiased=False),anchor,memory],1)
    shared=[track,context,track*free,torch.ones_like(track[:,:1])]
    near=neighbors(track,1)
    if arm=="ordinary":
        extra=neighbors(track,3)
    else:
        # Context multiplies signed displacements. Coefficients are jointly learned.
        flow=F.avg_pool2d(h.mean(2),5,stride=1,padding=2,count_include_pad=False)
        extra=[v*flow[:,int(k>=2):int(k>=2)+1] for k,v in enumerate(near)]
    return torch.cat(shared+near+extra,1).movedim(1,-1).contiguous()


class Moments:
    def __init__(self): self.gram=None

    def add(self,x,y):
        z=torch.cat([x,y.flatten(1,2).movedim(1,-1)],-1).reshape(-1,x.shape[-1]+40)
        g=(z.T@z).double()
        self.gram=g if self.gram is None else self.gram+g

    def solve(self,penalty=.012):
        g=self.gram
        xx,xy,yy=g[:-40,:-40],g[:-40,-40:],g[-40:,-40:]
        regular=xx+torch.diag(penalty*xx.diag().clamp_min(xx.diag().max()*1e-10))
        w=torch.linalg.solve(regular,xy)
        # Eigenvectors maximizing the regularized explained output sum of squares.
        explain=xy.T@w
        def basis(a): return torch.linalg.eigh((a+a.T)*.5)[1].flip(1).float().cpu()
        return dict(w=w.float().cpu(),predictable=basis(explain),energy=basis(yy))


def decode(x,ck,basis=None,rank=None):
    w=ck["w"]
    if rank:
        v=ck[basis][:,:rank]
        w=(w@v)@v.T
    p=x@w
    return p.movedim(-1,1).unflatten(1,(2,20))


def device_ck(ck):
    return {k:v.cuda() if isinstance(v,torch.Tensor) else v for k,v in ck.items()}


class Operator:
    """One set of weights for all protocols and all nine windows."""
    def __init__(self,arm,seed,native,ck=None):
        self.native=native
        if ck is None: ck=torch.load(WEIGHTS/f"{arm}-{seed}.pt",map_location="cpu")
        self.ck=device_ck(ck)
        self.arm=ck["arm"]
        self.simple=Forecast("simple",seed,native)
        self.pending=None

    def reset(self,h):
        self.initial=h.clone()
        self.prev=torch.zeros_like(h)
        self.pending=None
        self.count=0

    def issue(self,h,protocol,b=None):
        if protocol not in ("short","unobserved","lttta") or self.pending is not None or self.count>=9:
            raise RuntimeError("Invalid issue sequence")
        s,b=self.simple.issue(h,b)
        x=design(self.arm,h,b,s,self.initial,self.prev,float(self.count>0 and protocol=="unobserved"))
        p=s+decode(x,self.ck)
        if protocol=="lttta": self.pending=s
        self.count+=1
        return p,b

    def reveal(self,y):
        if self.pending is None: raise RuntimeError("A measured-stream forecast must be issued first")
        self.prev=y-self.pending
        self.pending=None
