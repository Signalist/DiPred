"""Joint residual readout of primary/offset forecast histories in a source velocity basis."""
import torch
from flow import Native
from spatial_subspace.common import Background
from wake_audit.engines import Suite, mix


class System:
    def __init__(self,domain,seed=42):
        self.domain=domain
        if domain=='dipred':
            self.base=Native();self.bg=Background()
        else:
            self.suite=Suite(seed=seed);self.base=self.suite.network('full')

    def reference(self,x,H,exclude=None):
        if self.domain=='dipred':return self.bg.memory(x,exclude).expand(-1,-1,H,-1,-1)
        return self.suite.query(x,H,exclude)[0]

    def center(self,x,h,b,r,t):
        if self.domain=='dipred':return b+self.bg.correction(x,h,b,t,r[:,:,:1])
        return b+mix(t//20,(4,16))*(r-b)


def phase(t):return 0 if t==0 else 1 if t<80 else 2 if t<200 else 3


def spectral_basis(data,rows):
    from .data import groups
    chunks=[]
    for batch in groups(rows,12):
        a=data.load(batch,400);s=a[:,:,:20].square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(1e-7)
        z=(a[:,:,::13]-a[:,:,:20].mean(2,keepdim=True))/s
        chunks.append(z.transpose(1,2).flatten(2).reshape(-1,4096))
    torch.manual_seed(815)
    _,_,u=torch.pca_lowrank(torch.cat(chunks),q=32,center=False,niter=3)
    return u[:,:16].contiguous()


def moments(a,ordered):
    n=a.shape[1]
    if n==1:return [a[:,0],a[:,0]*0,a[:,0]*0]
    if not ordered:a=a.sort(1).values
    v=torch.linspace(-1,1,n,device=a.device);v2=v.square()-v.square().mean()
    return [a.mean(1),(a*v[None,:,None]).mean(1),(a*v2[None,:,None]).mean(1)]


class Path:
    def __init__(self,system,x,H,U,arm,weights=None,exclude=None):
        self.sys=system;self.x=x;self.ref=system.reference(x,H,exclude);self.prev=x[:,:,:1].expand(-1,-1,5,-1,-1)
        self.u=U;self.h=x;self.weights=weights;self.arm=arm
        self.scale=x.square().mean((1,2,3,4)).sqrt().clamp_min(1e-7)
        self.mean=x.mean(2,keepdim=True);self.init=self.encode(x-self.mean)
        self.calls=0

    def encode(self,z):
        return (z.transpose(1,2).flatten(2)@self.u)/(64*self.scale[:,None,None])

    def decode(self,a):
        return ((a@self.u.T)*(64*self.scale[:,None,None])).reshape(len(a),-1,2,32,64).transpose(1,2)

    def step(self,t,collect=False):
        h=self.h;x=self.x;arm=self.arm;r=self.ref[:,:,t:t+20]
        use_aux=arm in ('ordered','unordered','gap_unordered','reverse','no_initial_gap')
        if use_aux:
            shifted=torch.cat((self.prev,h[:,:,:15]),2).contiguous()
            b,shadow=self.sys.base(torch.cat((h,shifted))).chunk(2)
            err=self.encode(h[:,:,-5:]-shadow[:,:,:5])
            if t==0:self.initial_error=err
            revision=self.encode(shadow[:,:,5:]-b[:,:,:15])
            self.calls+=2
        else:
            b=self.sys.base(h.contiguous());self.calls+=1
        center=self.sys.center(x,h,b,r,t)
        ordered=arm!='unordered'
        z=[self.scale.log()[:,None],self.encode(self.mean)[:,0]]
        for a in (self.init,self.encode(h-self.mean),self.encode(b-self.mean),self.encode(r-self.mean)):
            z.extend(moments(a,ordered))
        if use_aux:
            for a in (self.initial_error if arm!='no_initial_gap' else err,err,revision):
                if arm=='reverse':a=a.flip(1)
                z.extend(moments(a,arm not in ('unordered','gap_unordered')))
        q=torch.cat(z,1);v=center
        if self.weights is not None:
            m=self.weights[phase(t)]
            f=((q-m['mu'])/m['sd']).clamp(-5,5)
            a=(f@m['coef']+m['bias']).reshape(len(x),20,-1)
            a=a.clamp(-m['limit'],m['limit'])
            v=center+self.decode(a)
        self.prev=h[:,:,-5:];self.h=v.contiguous()
        return v,b,center,q


def regress(x,y):
    x=x.double();y=y.double();mu=x.mean(0);sd=x.std(0,unbiased=False).clamp_min(.001)
    f=((x-mu)/sd).clamp(-5,5);bias=y.mean(0);target=(y-bias).flatten(1)
    gram=f.T@f;gram.diagonal().add_(.15*len(x))
    beta=torch.linalg.solve(gram,f.T@target)
    return {k:v.float() for k,v in dict(mu=mu,sd=sd,coef=beta,bias=bias.flatten(),limit=y.abs().quantile(.975,dim=0).clamp_min(.0001)).items()}
