"""Forward online probes with zero-start state. Features belong to the issued window."""
import json
import torch
from research.reset_innovation.common import previous, patch, add_bias, path_stats
from research.cross_backbone_residual.linear import features
from .source import CONFIG, OUT, inputs, columns
from .validation import get_model

def setup(back):
    m=get_model(back)
    lock=json.loads((OUT/f"probe-lock-{back}.json").read_text())
    m["b"]=m["dirs"][lock["direction"]]
    m["ck"]=previous(back)
    m["ck"]["mu"]=m["ck"]["mu"].cuda()
    grams=[torch.load(path_stats(back,"fit",i),map_location="cuda").diagonal()[:1081] for i in range(5)]
    diag=sum(grams)
    m["full_scale"]=(diag/diag[0]).sqrt().clamp_min(1e-8)
    return m

class Stream:
    def __init__(self,m,policies):
        self.m=m
        self.policies=policies  # {output name: (family, step)}
        self.prev_b=self.prev_error=None
        self.weights={}
        self.last_change={}
        self.age=0
        self.pending=False

    def issue(self,h,b,p):
        if self.pending:
            raise RuntimeError("Reveal the outstanding issue before forecasting again")
        self.pending=True
        m=self.m
        self.base=p
        self.braw=b
        if self.age==0:return {k:p for k in self.policies}
        x=inputs(h,b,p,self.prev_error,m["spatial"])[0].double()/m["scale"]
        v=m["b"]
        self.x=x
        self.par={}
        hist=x@(m["w"]@v)@v.T
        now=x[:,:44]@(m["now"]@v)@v.T
        self.off={"offline":now,"fixed":hist,"amp":hist,"direct_equal":hist,
                  "direct_free":x@m["w"],"full3":torch.zeros_like(hist),
                  "site":torch.zeros_like(hist)}
        if any(f=="full3" and eta for f,eta in self.policies.values()):
            ck=m["ck"]
            z=features(h,b,(h-self.prev_b)[:,None],ck["scale"],ck["mu"])
            self.z=add_bias(patch(z[:,1:])).double()/m["full_scale"]
        self.delta={}
        self.without_last={}
        result={}
        for k,(family,eta) in self.policies.items():
            d=self.off[family]
            if k in self.weights:
                d=d+self.read(family,self.weights[k])
            self.delta[k]=d
            self.without_last[k]=d if k not in self.last_change else d-self.read(family,self.last_change[k])
            result[k]=p+d.reshape(32,64,2,20).permute(2,3,0,1)[None].float()
        return result

    def read(self,f,w):
        if f=="site":return w@self.m["b"].T
        if f=="amp":return (self.x@w)@self.m["b"].T
        if f=="direct_equal":return self.x@(w*self.m["direct_axis"])
        return (self.z if f=="full3" else self.x)@w

    def reveal(self,y):
        if not self.pending:
            raise RuntimeError("A reveal requires previously issued features")
        self.pending=False
        err=y-self.base
        stats={}
        if self.age:
            e=columns(err)[0].double()
            v=self.m["b"]
            # Reuse the same issued design and damped per-window normal matrix across steps.
            factors={}
            for k,(family,eta) in self.policies.items():
                residual=e-self.delta[k]
                old_loss=residual.square().mean()
                last_effect=(e-self.without_last[k]).square().mean()-old_loss
                new_loss=old_loss
                if eta:
                    if family=="site":
                        # Static pixel effects, cumulative mean with eta pseudo-count shrinkage.
                        step=(residual@v)/(self.age+1/eta)
                    else:
                        x=self.z if family=="full3" else self.x
                        if family not in factors:
                            gram=x.T@x/len(x)
                            if family=="direct_equal":
                                axis=self.m["direct_axis"]
                                gram=gram*(axis@axis.T)
                            gram.diagonal().add_(CONFIG["online_damping"])
                            factors[family]=torch.linalg.cholesky(gram)
                        cross=x.T@residual/len(x)
                        if family=="amp":cross=cross@v
                        if family=="direct_equal":cross=(cross*self.m["direct_axis"]).sum(1,keepdim=True)
                        step=eta*torch.cholesky_solve(cross,factors[family])
                    self.weights[k]=step if k not in self.weights else self.weights[k]+step
                    self.last_change[k]=step
                    new_loss=(residual-self.read(family,step)).square().mean()
                stats[k]=(float(old_loss-new_loss),float(last_effect))
        self.prev_error=err
        self.prev_b=self.braw
        self.age+=1
        return stats
