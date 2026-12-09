"""Source-only, one intervention at lead five. Privileged outputs live under oracle/."""
import pandas as pd
import torch
from research.temporal_residual.data import simple
from research.residual_autoresearch.state_train import dataset
from research.residual_autoresearch.state import State
from research.residual_autoresearch.record import MODELS as OLD
from .common import OUT,job,sha

def norm(x):return x.square().mean((-1,-2),keepdim=True).sqrt()

def replacements(p,t,random):
    a,b,n=[torch.fft.fft2(v.double(),norm="ortho") for v in (p,t,random)]
    aa,bb=a.abs(),b.abs()
    small=(aa<=aa.square().mean((-1,-2),keepdim=True).sqrt()*1e-6+1e-12)|(bb<=bb.square().mean((-1,-2),keepdim=True).sqrt()*1e-6+1e-12)
    phase=lambda v:v/v.abs().clamp_min(1e-25)
    modes={"phase":torch.where(small,a,aa*phase(b)),"amplitude":torch.where(small,a,bb*phase(a)),
           "both":b,"random":aa*phase(n)}
    out={}
    for k,v in modes.items():
        q=torch.fft.ifft2(v,norm="ortho");assert q.imag.abs().max()<1e-8
        out[k]=q.real.float()
    return out,small.float().mean((1,2,3))

@torch.inference_mode()
def main():
    from reliability.backbone import configure
    configure()
    u,e,meta=dataset("calibration",simple(42))
    for kind in ("S-NT","S-NR","S-D"):
        ck=OLD/f"{kind}-271-1000.pt";net=State(kind).cuda().eval();net.load_state_dict(torch.load(ck)["model"])
        with job("O-"+kind,"old-"+kind,"oracle",dict(seed=271,phase_seed=481,weight=sha(ck),lead=5,rms_fraction=.2)) as stat:
            rows=[]
            for i in range(0,len(e),6):
                x,t=u[i:i+6],e[i:i+6];ctx,ini=net.prepare(x)
                state=ini[:,0]
                def advance(j,last):
                    return net.advance(ctx[:,j],ini[:,j-1] if net.mode=="direct" else last)
                for j in range(1,5):state=advance(j,state)
                rng=torch.Generator(device="cuda").manual_seed(481+i)
                cand,small=replacements(state,t[:,:,4],torch.randn(state.shape,generator=rng,device="cuda"))
                for strength in ("component","matched"):
                    for label,q0 in dict(legal=state,**cand).items():
                        diff=q0-state
                        if strength=="matched" and label!="legal":
                            rms=lambda v:v.square().mean((1,2,3),keepdim=True).sqrt()
                            diff=diff*(.2*rms(t[:,:,4])/rms(diff).clamp_min(1e-12))
                        q=state+diff
                        mag=norm(diff).square().mean((1,2,3)).sqrt()*.02
                        for j in range(4,20):
                            if j>4:q=advance(j,q)
                            err=(q-t[:,:,j]).square().mean((1,2,3))*.02**2
                            for m,v,d,sm in zip(meta[i:i+6],err.tolist(),mag.tolist(),small.tolist()):
                                rows.append((m["file"],m["start"],label,strength,j+1,v,d,sm))
            dest=OUT/"oracle"/f"single-{kind}.csv.gz"
            pd.DataFrame(rows,columns="file start refresh strength lead mse injected_rms near_zero_fraction".split()).to_csv(dest,index=False)
            stat.update(result="oracle/"+dest.name,sha256=sha(dest))
if __name__=="__main__":main()

