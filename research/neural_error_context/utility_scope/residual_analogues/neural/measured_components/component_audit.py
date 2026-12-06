"""Verify trained projections and run the physical NumPy issuance entry point."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from fit_components import ARMS, HERE, OUT, metrics, predict, restrict
from fit_material import banks, set_device
from issue_measured import Issue
from kinematics_data import digest
from measured_attention import ANCHOR, ID, StateReadout, available, choose
from spatial_projector import GradientProjector


def model_from(head,step=720):
    evidence=json.loads((OUT/"receipt.json").read_text())
    weight=OUT/f"{head}_{step}.pt"
    assert digest(weight)==evidence["training"][head]["weights"][str(step)]
    m=StateReadout().cuda().eval()
    m.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return m


class ComponentModel(torch.nn.Module):
    def __init__(self,model,projection,part):
        super().__init__()
        self.model=model
        self.project=projection
        self.part=part

    def forward(self,*features):
        d,z,a=self.model(*features)
        return restrict(self.project,d,self.part),z,a


def live_issue(head,step=720):
    part,arm=ARMS[head]
    issue=Issue(arm,step=step)
    issue.model=ComponentModel(model_from(head,step),GradientProjector().cuda(),part).eval()
    return issue


def training_verify():
    locked=json.loads((OUT/"receipt.json").read_text())
    assert locked["code"]==digest(HERE/"fit_components.py")
    assert locked["operator_code"]==digest(HERE/"spatial_projector.py")
    assert locked["new_native_calls_offline"]==locked["proof_files_opened"]==0
    raw=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    assert len(raw)==locked["physical_leads"]==64800
    assert not raw.duplicated([*ID,"checkpoint","arm","lead"]).any()
    assert raw.groupby([*ID,"checkpoint","arm"]).lead.size().eq(20).all()
    for arm,q in locked["training"].items():
        assert q["exact_zero_start"] and min(q["step3_state_and_support_gradient"])>0
        for s,h in q["weights"].items():
            assert digest(OUT/f"{arm}_{s}.pt")==h
    figs=list(OUT.glob("*.png"))
    assert len(figs)==6
    for p in figs:
        with Image.open(p) as im:
            assert im.width*2==im.height*5
    return len(raw)


def split_alignment(projection,model_bank,batch,ix,split):
    e=batch["y"]-batch[ANCHOR]
    features={a:available(batch,a) for a in ("signed_native","signed_history")}
    all_scores=[]
    xg,xr=projection.split(e)
    assert torch.allclose(xg+xr,e,rtol=5e-6,atol=5e-8)
    for head,m in model_bank.items():
        part,arm=ARMS[head]
        d=restrict(projection,predict(m,features[arm],arm),part)
        e_part=xg if part=="gradient" else xr
        component=metrics(e_part,d)
        full=metrics(e,d)
        data=pd.DataFrame(full,columns=["full_base","full_mse","energy","dot"])
        data["component_base"]=component[:,0]
        data["component_mse"]=component[:,1]
        assert np.allclose(data.full_mse-data.full_base,data.component_mse-data.component_base,atol=2e-9,rtol=2e-5)
        info=ix[list(ID)].reset_index(drop=True)
        all_scores.append(pd.concat((info,data),axis=1).assign(arm=head,source_split=split))
    return pd.concat(all_scores,ignore_index=True)


@torch.inference_mode()
def audit():
    leads=training_verify()
    d,ix,_=banks()
    f,fi=choose(d,ix,"fit")
    v,vi=choose(d,ix,"development")
    models={k:model_from(k) for k in ARMS}
    proj=GradientProjector().cuda()
    measurements=pd.concat((split_alignment(proj,models,f,fi,"fit"),split_alignment(proj,models,v,vi,"held")))
    measurements.to_csv(OUT/"fitted_component_alignment_windows.csv.gz",index=False)
    keys=["source_split","panel","stratum","arm","file"]
    f_summary=measurements.groupby(keys)[["full_base","full_mse","energy","dot","component_base","component_mse"]].mean()
    f_summary.groupby(level=keys[:-1]).mean().to_csv(OUT/"fitted_component_alignment.csv")
    select=vi[vi.stratum.eq("transition")].index.to_numpy()[:3]
    x,y,s=(v[k][select] for k in ("x","y",ANCHOR))
    samples=[]
    for head in ("gradient_native","remainder_history"):
        part,arm=ARMS[head]
        feat=available({k:w[select] for k,w in v.items()},arm)
        d,*_=models[head](*feat,arm)
        cache=s+restrict(proj,d,part)
        model=live_issue(head)
        p,p0=model.run(x)
        error=float((p-cache).abs().max())
        drift=abs(float((p-y).square().mean()/(cache-y).square().mean())-1)
        assert model.steps==[99,66,33,0] and error<.003 and drift<.008,(head,error,drift)
        time=[]
        for n in range(4):
            torch.cuda.synchronize()
            t=perf_counter()
            one,_=model.run(x[:1])
            torch.cuda.synchronize()
            assert one.shape==(1,2,20,32,64)
            if n:
                time.append(1000*(perf_counter()-t))
        samples.append(dict(arm=head,verified_windows=len(x),native_denoises=4,steps=model.steps,max_physical_difference=error,
                            center_max_difference=float((s-p0).abs().max()),relative_mse_drift=drift,
                            p50_batch1_ms=float(np.median(time))))
    pd.DataFrame(samples).to_csv(OUT/"online.csv",index=False)
    receipt=dict(code=digest(Path(__file__)),training_identity=digest(OUT/"receipt.json"),real_verified_leads=leads,
                 real_online_windows=sum(i["verified_windows"] for i in samples),align_records=len(measurements),
                 proof_files_opened=0)
    (OUT/"audit_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified",leads,"actual leads, component utility and six single-trajectory physical replays.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit",action="store_true")
    parser.add_argument("--step",type=int,default=720)
    parser.add_argument("arm",choices=ARMS,nargs="?")
    parser.add_argument("observed",type=Path,nargs="?")
    parser.add_argument("forecast",type=Path,nargs="?")
    a=parser.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not (a.arm and a.observed and a.forecast):
            parser.error("supply arm, observation and forecast, or use --audit")
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        one=x.ndim==4
        y,_=live_issue(a.arm,a.step).run(x[None] if one else x)
        np.save(a.forecast,(y[0] if one else y).cpu().numpy())
