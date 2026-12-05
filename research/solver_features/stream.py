"""Publication and maturity are separate entry points. A new object begins each trajectory."""
import itertools
import torch
import torch.nn.functional as F
from .core import CFG,gram,solve,direct_step,descriptor,pick

def add_field(base,delta):
    return base+delta.reshape(32,64,2,20).permute(2,3,0,1)[None].float()

def gain(g,c,d):
    return ((2*c-g@d)*d).sum()/40

class NeuralStream:
    def __init__(self,net,unit,kind):
        self.net=net;self.unit=unit;self.kind=kind
        self.hist=[];self.pending=False
        self.arms=[kind,kind+"_fixed",kind+"_zero"]+(["E"] if kind=="B" else [])

    def issue(self,x,p):
        if self.pending:raise RuntimeError("previous forecast has not matured")
        self.pending=True
        self.z=None if x is None else self.net(x[None])[0].double()
        if self.z is None:return {k:p for k in self.arms}
        z=self.z;prior=self.net.w0.double()
        heads={k:prior for k in self.arms}
        heads[self.kind+"_zero"]=torch.zeros_like(prior)
        if self.hist:
            s=torch.stack(self.hist[-4:]).mean(0)
            g,c=s[:,:16],s[:,16:]
            heads[self.kind]=solve(g,c,prior,CFG["ridge"])
            heads[self.kind+"_zero"]=solve(g,c,torch.zeros_like(prior),CFG["ridge"])
            if self.kind=="B":heads["E"]=direct_step(g,c,prior)
        self.head=heads[self.kind]
        return {k:add_field(p,z@w*self.unit) for k,w in heads.items()}

    def reveal(self,e):
        if not self.pending:raise RuntimeError("issue required")
        self.pending=False
        if self.z is None:return {}
        z=self.z;prior=self.net.w0.double();g,c=gram(z,e/self.unit)
        values={}
        d=self.head-prior
        if self.hist:
            s=torch.stack(self.hist[-4:]).mean(0);sg,sc=s[:,:16],s[:,16:]
            values=dict(support_gain=float(gain(sg,sc-sg@prior,d))*self.unit**2,
                query_gain=float(gain(g,c-g@prior,d))*self.unit**2,
                query_Q=float(((g@d)*d).sum()/40)*self.unit**2,
                gram_distance=float((sg-g).norm()/g.norm().clamp_min(1e-12)),
                feature_cos=float(F.cosine_similarity(sg.flatten(),g.flatten(),dim=0)))
            if len(self.hist)>=8:
                # Six 4-element subsets, same mean age 4.5, no query labels in their heads.
                ws=[]
                for i,j in itertools.combinations(range(4),2):
                    gs=torch.stack([self.hist[-8+k] for k in (i,7-i,j,7-j)]).mean(0)
                    ws.append(solve(gs[:,:16],gs[:,16:],prior,CFG["ridge"]))
                w=torch.stack(ws);v=w-w.mean(0)
                values["subset_variance"]=float(((g@v)*v).sum((1,2)).mean()/40)*self.unit**2
        self.hist.append(torch.cat([g,c],1))
        self.hist=self.hist[-8:]
        return values

class FixedStream:
    def __init__(self,m,sd):
        self.w=m["w"];self.sd=sd;self.hist=[];self.desc=[];self.pending=False
        self.arms=["A","recent","spread","similar","stratified","middle"]

    def issue(self,x,p):
        if self.pending:raise RuntimeError("unrevealed")
        self.pending=True;self.x=x;self.picks={}
        if x is None:return {k:p for k in self.arms}
        n=len(self.hist);self.q=descriptor(x)/self.sd
        self.picks=pick(n,torch.stack(self.desc) if n else None,self.q)
        self.picks["A"]=list(range(max(0,n-4),n))
        output={}
        for k,ix in self.picks.items():
            w=self.w
            if ix:
                s=torch.stack([self.hist[i] for i in ix]).mean(0)
                w=solve(s[:,:84],s[:,84:],w,CFG["ridge"] if k=="A" else 10.)
            output[k]=add_field(p,x@w)
        return output

    def reveal(self,e):
        if not self.pending:raise RuntimeError("issue required")
        self.pending=False
        if self.x is not None:
            g,c=gram(self.x,e)
            self.hist.append(torch.cat([g,c],1))
            self.desc.append(self.q)
