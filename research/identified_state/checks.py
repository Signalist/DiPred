"""Independent physical, numerical and causal tests on held validation windows."""
import numpy as np
import torch
from torch.nn import functional as F
from .core import *
from .model import identify,Factors,OutputLinear
from .fixed import Grid,cg
from .train import restore
from .oracle import double_factor


def run():
    grid=Grid();cases=[];dg=w.read_json(OUT/'grid.json')['ridge'];rank=w.read_json(OUT/'learned.json')['rank']
    for seed in SEEDS:
        p=Panel('selection',seed);net=restore('cross',rank,seed)
        assert all(p.ids[i][0]==p.ids[j][0] and p.ids[j][2]-p.ids[i][2]==200 for i,j in p.pairs)
        i,j=p.pairs[0];ix=slice(i,i+1);jx=slice(j,j+1)
        h=grid.rhs(p.e[ix])[0];zz=torch.linspace(-.7,.6,64,device=w.DEVICE,dtype=torch.float64)
        interp=F.interpolate(zz.reshape(1,2,4,8),size=(32,64),mode='bilinear',align_corners=False).flatten()
        torch.testing.assert_close(grid.u@zz,interp)
        error=p.e[ix].double()
        obj=((interp[None,None]-error)**2).mean()
        predicted=error.square().mean()-2*h.dot(zz)+zz.dot(grid.g@zz)
        torch.testing.assert_close(obj,predicted)
        for lam in (0.,dg):
            exact=identify(grid.g[None],h[None],lam,zz[None])[0]
            iterative,n,res=cg(grid.g,h,lam,zz)
            torch.testing.assert_close(exact,iterative,rtol=2e-6,atol=2e-7)
        maxeq=[]
        for a,m in [('cross',net),('cosa',restore('cosa',16,seed))]:
            f=double_factor(m(*p.items(ix)));g=f.gram();rhs=f.rhs(error)
            # Explicit contraction of at most four lead frames. No all-lead Jacobian.
            gs=torch.zeros_like(g);hs=torch.zeros_like(rhs)
            for start in range(0,200,4):
                if a=='cross':v=f.a[:,None,:,:]*f.t[:,start:start+4,None,:]
                else:
                    c=f.c[:,None].expand(-1,4,-1,-1,-1)
                    one=torch.cat((c,f.f[:,start:start+4,: ,None,:]),3)*f.g[:,None,:,:,None]
                    one=one.permute(0,1,2,4,3);zeros=torch.zeros_like(one)
                    v=torch.cat([torch.cat([one[:,:,:1],zeros[:,:,:1]],-1),
                                 torch.cat([zeros[:,:,1:],one[:,:,1:]],-1)],2).flatten(2,3)
                mat=v.reshape(1,-1,v.size(-1));y=error[:,start:start+4].flatten(1)
                gs+=mat.transpose(1,2)@mat/error.numel()
                hs+=(y[:,:,None]*mat).sum(1)/error.numel()
            torch.testing.assert_close(gs,g,atol=1e-10,rtol=1e-10)
            torch.testing.assert_close(hs,rhs,atol=1e-10,rtol=1e-10)
            maxeq.append(float((gs-g).abs().max()))
        fs=net(*p.items(ix));fq=net(*p.items(jx));z=identify(fs.gram(),fs.rhs(p.e[ix]),.1).float()
        out=fq.apply(z)
        derivative=torch.autograd.grad((out-p.e[jx]).square().mean(),(fs.a,fq.a,z))
        assert all(v.norm()>0 and v.isfinite().all() for v in derivative)
        with torch.no_grad():
            none=fq.apply(torch.zeros_like(z));assert not none.count_nonzero()
            perturbed=p.e[ix].clone();perturbed[:,:180]+=.4
            other=identify(fs.gram(),fs.rhs(perturbed),.1).float()
            later=float((out-fq.apply(other)).abs().max()*SCALE);assert later>1e-6
            # Changing query supervision changes only subsequent scoring; reconstruct the query from Q and support.
            targets=[p.e[jx],p.e[jx]+1.]
            outputs=[];scores=[]
            for label_after_issue in targets:
                issued=net(*p.items(jx)).apply(identify(fs.gram(),fs.rhs(p.e[ix]),.1).float())
                outputs.append(w.gpu_hash(issued));scores.append(float((issued-label_after_issue).square().mean()))
            assert outputs[0]==outputs[1] and scores[0]!=scores[1]
        cases.append(dict(seed=seed,quadratic_gap=float((obj-predicted).abs()),cg_steps=n,cg_normal_residual=res,
                         gram_error=maxeq,gradient_norms=[float(v.norm()) for v in derivative],query_label_invariance=True,
                         altered_support_max_physical=later,zero_identity=True))
    w.save_json(OUT/'checks.json',cases);print('numerical and causal checks passed',flush=True)


if __name__=='__main__':w.setup();run()
