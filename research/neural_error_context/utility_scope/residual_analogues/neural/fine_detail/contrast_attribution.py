"""Locate the residual alignment along or outside the legally predicted contrast."""

import json

import pandas as pd
import torch

from analyze_alignment import paired
from band_basis import bands
from fit_material import set_device
from kinematics_data import digest
from measured_overlap import IDENT
from revision_data import load_roles
from revision_refs import compare_simple
from sampling_check import H, W, reconstructions
from visible_contrast import ARMS, BASE, HERE, OUT as VISIBILITY, features, output

DEST=HERE/"attribution"


def components(contrast,estimate):
    a,h=(v.double().flatten(1) for v in (contrast,estimate))
    power=h.square().sum(1,keepdim=True).clamp_min(1e-16)
    projected=h*((a*h).sum(1,keepdim=True)/power)
    check=(projected*(a-projected)).sum(1).abs()/a.square().sum(1).clamp_min(1e-16)
    assert check.max()<1e-12
    return projected.reshape_as(contrast).float(),(a-projected).reshape_as(contrast).float()


@torch.inference_mode()
def main():
    set_device()
    DEST.mkdir(exist_ok=True)
    info=json.loads((VISIBILITY/"receipt.json").read_text())
    assert info["code"]==digest(HERE/"visible_contrast.py")
    data,idx,archive=load_roles(("source_selection",),["x","y","native",BASE,"ordinary_logit","empirical"])
    compare_simple(data)
    known={k:v for k,v in data.items() if k!="y"}
    raw,files=reconstructions(idx,data["y"])
    truth=data["y"][:,:,:,H,W]
    center=.5*(data[BASE]+data["ordinary_logit"])
    target=bands(truth-center[:,:,:,H,W])[0]
    contrast=bands(truth-raw["curvature_cancelled"])[0]
    values=[]
    for arm in ARMS:
        x=features(known,arm)
        matrix=x.new_tensor(info["weights"][f"{arm}_contrast"])
        estimate=output(x,matrix)
        along,other=components(contrast,estimate)
        for window,cut in (("all",slice(None)),("first",slice(0,1)),("late5",slice(15,20))):
            y=target[:,:,cut].flatten(1)
            paths={"whole_contrast":contrast[:,:,cut],"predicted_shape":along[:,:,cut],"outside_predicted_shape":other[:,:,cut]}
            for name,wave in paths.items():
                p=wave.flatten(1)
                denom=p.square().sum(1).clamp_min(1e-14)
                numerator=(y*p).sum(1)
                scale=(numerator/denom).clamp(0,2)
                stats=torch.stack((y.square().mean(1),p.square().mean(1),(y*p).mean(1),
                                   (y-p*scale[:,None]).square().mean(1)),dim=-1).cpu().numpy()
                a=idx[list(IDENT)].reset_index(drop=True)
                v=pd.DataFrame(stats,columns=["unchanged","energy","inner","oracle_mse"])
                values.append(pd.concat((a,v),axis=1).assign(arm=arm,window=window,component=name))
    t=pd.concat(values,ignore_index=True)
    assert len(t)==45*3*3*3
    t.to_csv(DEST/"windows.csv",index=False)
    idx2=["role","domain","rate","file","arm","window","component"]
    metrics=["unchanged","energy","inner","oracle_mse"]
    f=t.groupby(idx2)[metrics].mean().reset_index()
    f.to_csv(DEST/"file_metrics.csv",index=False)
    intervals=[]
    for key,g in f.groupby(idx2[-3:]):
        known=g.assign(choice="unchanged",mse=g.unchanged)
        oracle=g.assign(choice="oracle",mse=g.oracle_mse)
        pair=paired(pd.concat((known,oracle)),"mse","choice","oracle","unchanged")
        packed={k:float(g[k].mean()) for k in metrics}
        intervals.append(dict(zip(idx2[-3:],key),**packed,**pair))
    pd.DataFrame(intervals).to_csv(DEST/"summary.csv",index=False)
    rec=dict(code=digest(HERE/"contrast_attribution.py"),learned_direction=digest(VISIBILITY/"receipt.json"),
             source=archive,original_sampling_files=len(files),held_windows=len(idx),row_count=len(t),
             truth_used_only_for_offline_decomposition=True,independent_confirmation_opened=0)
    (DEST/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Checked fitted and remaining contrast directions on",len(idx),"official windows",flush=True)


if __name__=="__main__":
    main()
