"""Test aperture and matched temporal spectrum after removing the history span."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from diagnose_covariance import RANK,col,coarse,fit_references,oracle,projector,settled
from issue_draws import ROOT,cache
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from spectral_phase_data import load as panels

OUT=ROOT/"controls"


def phase_surrogate(x):
    f=torch.fft.rfft(x.double(),dim=3)
    g=torch.Generator().manual_seed(96031)
    angle=(torch.rand(f.shape[3],generator=g,dtype=f.real.dtype)*2*torch.pi).to(f.device)
    angle[0]=angle[-1]=0
    turn=torch.polar(torch.ones_like(angle),angle)
    z=torch.fft.irfft(f*turn.view(1,1,1,-1,1,1),n=x.shape[3],dim=3)
    recon=torch.fft.rfft(z,dim=3)
    torch.testing.assert_close(recon.abs(),f.abs(),rtol=1e-8,atol=1e-9)
    torch.testing.assert_close(recon[:,:,0]*recon[:,:,1].conj(),f[:,:,0]*f[:,:,1].conj(),rtol=1e-8,atol=1e-9)
    return z


def without_history(v,h):
    residual=v-(v@h.transpose(-2,-1))@h
    _,s,z=torch.linalg.svd(residual,full_matrices=False)
    assert s.min()>1e-9 and (z@h.transpose(-2,-1)).abs().max()<1e-7
    return z


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    prior=read_json(ROOT/"diagnosis"/"receipt.json")
    issue=read_json(ROOT/"issue.json")
    assert prior["issue"]==sha_file(ROOT/"issue.json")
    history,_=panels()
    store=[]
    for domain,p in history.items():
        buf=cache(domain)
        assert sha_file(buf)==issue["sources"][domain]["fingerprint"]
        v=torch.load(buf,map_location="cpu",weights_only=False)
        ix=v["indices"]
        act=p.target[ix].cpu()
        origin=p.base[ix].cpu()
        e=act-origin
        truth=coarse(settled(e)).cuda()
        h,_=projector(fit_references(p,ix))
        shift=oracle(h,truth)
        for j,raw in enumerate(v["draws"].cuda().double()):
            centered=raw-raw.mean(1,keepdim=True)
            shift_and_phase=dict(aligned=centered,spatial_shift=centered.roll((2,4),dims=(-2,-1)),
                                 phase=phase_surrogate(centered))
            for strategy,field in shift_and_phase.items():
                q,_=projector(field)
                both=without_history(q,h)
                single=oracle(q,truth)
                combined=oracle(both,truth)
                arm_scores=dict(frozen_base=origin,history=origin+shift,sole=origin+single,joint=origin+shift+combined)
                for label,predicted in arm_scores.items():
                    a=(predicted-act).double().square().mean((1,3,4))
                    for row,leads in zip(v["rows"],a.tolist()):
                        d={k:row[k] for k in ("file","origin","rate","boundary","group")}
                        store.extend(dict(d,domain=domain,repeat=j,mode=strategy,arm=label,lead=i,mse=z)
                                     for i,z in enumerate(leads,1))
    t=pd.DataFrame(store)
    t.to_csv(OUT/"leads.csv.gz",index=False)
    stats=[]
    for (domain,j),w in t.groupby(["domain","repeat"]):
        z=w.groupby(["group","file","mode","arm"]).mse.mean().unstack(["mode","arm"])
        for arm in ("sole","joint"):
            p=z.xs(arm,level="arm",axis=1).copy()
            p["history_only"]=z[("aligned","history")]
            for ref in ("spatial_shift","phase","history_only"):
                stats.append(dict(domain=domain,repeat=j,arm=arm,reference=ref,**boot(p[["aligned",ref]],gain)))
    effects=pd.DataFrame(stats)
    effects.to_csv(OUT/"paired.csv",index=False)
    print(effects[["domain","repeat","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),previous=sha_file(ROOT/"diagnosis"/"receipt.json"),
          native_denoises_added=0,phase_control_power_verified=True,rank=RANK,rows=len(t),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
