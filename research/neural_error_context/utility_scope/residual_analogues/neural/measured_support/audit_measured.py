"""Assess held residual alignment, fitting behaviour and the observation-only entry point."""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from analyze_alignment import paired
from fit_material import REFERENCES, banks, set_device
from issue_measured import Issue, restore
from kinematics_data import digest
from learned_basis import field_from, tiles
from measured_attention import ANCHOR, ARMS, HEAD, HERE, ID, OUT, available, choose

STAT=("mse","center_mse","energy","dot","cosine")


def calc(e,d):
    dims=(1,2,3,4)
    risk=e.square().mean(dims)
    power=d.square().mean(dims)
    dot=(e*d).mean(dims)
    mse=(e-d).square().mean(dims)
    assert torch.allclose(mse,risk+power-2*dot,rtol=1e-5,atol=2e-9)
    corr=dot/(risk*power).clamp_min(1e-20).sqrt()
    return torch.stack((mse,risk,power,dot,corr),dim=-1).cpu().numpy()


def infer(data,net):
    all_features={k:available(data,k) for k in ARMS}
    n=len(data["x"])
    deltas={}
    for arm,m in net.items():
        f=all_features[arm]
        pieces=[m(*(v[start:start+16] for v in f),arm)[0] for start in range(0,n,16)]
        deltas[arm]=torch.cat(pieces)
    return all_features,deltas


def meta_columns(index):
    return index[list(ID)].reset_index(drop=True)


def fit_scales(data,index,net):
    _,deltas=infer(data,net)
    e=data["y"]-data[ANCHOR]
    bank=[]
    amps={}
    for k,d in deltas.items():
        frame=pd.DataFrame(calc(e,d),columns=STAT)
        results=pd.concat((meta_columns(index),frame),axis=1)
        group=results.groupby("file")[list(STAT)].mean().mean()
        amps[k]=float(np.clip(group["dot"]/max(1e-15,group.energy),0,1))
        bank.append(results.assign(arm=k))
    return pd.concat(bank,ignore_index=True),amps


def probes(data,index,net,alpha):
    feat,deltas=infer(data,net)
    e=data["y"]-data[ANCHOR]
    target=tiles(e)
    shapes={k:tiles(v) for k,v in deltas.items()}
    radii={k:v.square().sum((3,5,6),keepdim=True).sqrt() for k,v in shapes.items()}
    common=torch.stack(list(radii.values())).mean(0)*torch.stack([v>1e-12 for v in radii.values()]).all(0)
    base=meta_columns(index)
    out=[]
    for k,delta in deltas.items():
        u=shapes[k]
        a=(target*u).sum((3,4,5,6),keepdim=True)/u.square().sum((3,4,5,6),keepdim=True).clamp_min(1e-15)
        b=(e*delta).sum((1,2,3,4),keepdim=True)/delta.square().sum((1,2,3,4),keepdim=True).clamp_min(1e-15)
        equal=field_from(u*common/radii[k].clamp_min(1e-12))
        alternatives={"actual":delta,"matched_energy":equal,"fit_amplitude":alpha[k]*delta,
                      "offline_window_ray":b.clamp(0,1)*delta,
                      "offline_tile_shrink":field_from(u*a.clamp(0,1)),
                      "offline_tile_ray":field_from(u*a.clamp_min(0))}
        for scope,d in alternatives.items():
            out.append(pd.concat((base,pd.DataFrame(calc(e,d),columns=STAT)),axis=1).assign(arm=k,variant=scope))
    model=net[HEAD]
    mismatched=[]
    reset_parts=[]
    for start in range(0,len(e),16):
        stop=start+16
        inputs=tuple(x[start:stop] for x in feat[HEAD])
        alternative=tuple(x[start:stop] for x in feat["mispaired_native"])
        mismatched.append(model(*alternative,HEAD)[0])
        saved=[]
        def reset_hidden(_,args):
            if not saved:
                saved.append(args[1])
            return args[0],saved[0]
        hook=model.state.register_forward_pre_hook(reset_hidden)
        try:
            reset_parts.append(model(*inputs,HEAD)[0])
        finally:
            hook.remove()
    reset=torch.cat(reset_parts)
    assert torch.equal(reset[:,:,0],deltas[HEAD][:,:,0])
    for name,d in (("same_weight_value_mismatch",torch.cat(mismatched)),("same_weight_reset",reset)):
        out.append(pd.concat((base,pd.DataFrame(calc(e,d),columns=STAT)),axis=1).assign(arm=HEAD,variant=name))
    out.append(pd.concat((base,pd.DataFrame(calc(e,torch.zeros_like(e)),columns=STAT)),axis=1).assign(
        arm=ANCHOR,variant="frozen"))
    score=pd.concat(out,ignore_index=True)
    power=score[score.variant.eq("matched_energy")].pivot(index=list(ID),columns="arm",values="energy").to_numpy()
    dist=np.ptp(power,axis=1)/np.maximum(power.max(1),1e-12)
    assert dist.max()<1e-6
    return score,float(dist.max())


def analyze(root,scored):
    kk=["panel","stratum","domain","role","rate","file","arm","variant"]
    f=scored.groupby(kk)[list(STAT)].mean().reset_index()
    f.to_csv(root/"diagnostic_files.csv",index=False)
    result=[]
    for (panel,stratum),v in f.groupby(["panel","stratum"]):
        extended=v.assign(action=v.arm+":"+v.variant)
        for variant in v[v.arm.eq(HEAD)].variant.unique():
            a=HEAD+":"+variant
            refs=[ANCHOR+":frozen"]
            if variant in ("actual","matched_energy","fit_amplitude"):
                refs.extend([k+":"+variant for k in ARMS[1:]])
            for ref in refs:
                z=extended[extended.action.isin((a,ref))]
                stat=paired(z,"mse","action",a,ref)
                result.append(dict(panel=panel,stratum=stratum,variant=variant,reference=ref,**stat))
    pd.DataFrame(result).drop_duplicates().to_csv(root/"diagnostic_paired.csv",index=False)


def verified_records(root):
    rec=json.loads((root/"receipt.json").read_text())
    assert rec["code"]==digest(HERE/"measured_attention.py") and rec["native_calls_for_train_or_score"]==0
    raw=pd.read_csv(root/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==rec["physical_lead_rows"]==90*20*(len(ARMS)+len(REFERENCES))*2
    assert set(raw.arm)==set(ARMS+REFERENCES)
    assert not raw.duplicated([*ID,"checkpoint","arm","lead"]).any()
    assert raw.groupby([*ID,"checkpoint","arm"],dropna=False).lead.size().eq(20).all()
    for key in ("draws_sha256","parameters","samples_drawn"):
        assert len({r[key] for r in rec["training"].values()})==1
    for name,v in rec["training"].items():
        assert v["exact_zero_initial_prediction"] and min(v["step3_support_and_state_gradient"])>0
        for step,h in v["weights"].items():
            assert digest(root/f"{name}_{step}.pt")==h
    for pict in root.glob("*.png"):
        with Image.open(pict) as im:
            assert 2*im.width==5*im.height


@torch.inference_mode()
def main():
    set_device()
    root=OUT/"42"
    verified_records(root)
    raw,index,_=banks()
    tf,ti=choose(raw,index,"fit")
    vf,vi=choose(raw,index,"development")
    nets={a:restore(a,root,720) for a in ARMS}
    source,alpha=fit_scales(tf,ti,nets)
    source.to_csv(root/"fit_projection_windows.csv.gz",index=False)
    grouped=source.groupby(["file","arm"])[list(STAT)].mean().groupby(level="arm").mean()
    grouped.assign(calibration=pd.Series(alpha)).to_csv(root/"fit_projection_summary.csv")
    held,precision=probes(vf,vi,nets,alpha)
    held.to_csv(root/"diagnostic_windows.csv.gz",index=False)
    analyze(root,held)
    online=[]
    j=vi[vi.stratum.eq("transition")].index.to_numpy()[:3]
    obs,y,ref=(vf[k][j] for k in ("x","y",ANCHOR))
    for arm in (HEAD,"signed_history"):
        launched=Issue(arm,root)
        delta,*_=nets[arm](*available({k:v[j] for k,v in vf.items()},arm),arm)
        cached=ref+delta
        live,original=launched.run(obs)
        d=float((live-cached).abs().max())
        center=float((original-ref).abs().max())
        ratio=abs(float((live-y).square().mean()/(cached-y).square().mean())-1.)
        assert d<.004 and center<.004 and ratio<.012,(arm,d,center,ratio)
        elapsed=[]
        for k in range(4):
            torch.cuda.synchronize()
            t=perf_counter()
            one,_=launched.run(obs[:1])
            torch.cuda.synchronize()
            assert one.shape==(1,2,20,32,64)
            if k:
                elapsed.append(1000*(perf_counter()-t))
        online.append(dict(arm=arm,windows=3,denoises=4,native_steps=launched.steps,max_velocity_drift=d,
                           simple_refit_max_drift=center,relative_mse_drift=ratio,p50_ms=np.median(elapsed)))
    pd.DataFrame(online).to_csv(root/"online.csv",index=False)
    receipt=dict(code=digest(Path(__file__)),issue_code=digest(HERE/"issue_measured.py"),source=digest(root/"receipt.json"),
                 validation_files=vi.file.nunique(),fit_projection_windows=len(source),held_diagnostics=len(held),
                 max_relative_energy_roundoff=precision,live_windows=6,live_denoises_each=4,
                 no_new_denoises_for_offline_diagnostics=True,confirmation_opened=0)
    (root/"diagnostic_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified",len(held),"measured projection/ablation records and six real four-denoise issuances.",
          flush=True)


if __name__=="__main__":
    main()
