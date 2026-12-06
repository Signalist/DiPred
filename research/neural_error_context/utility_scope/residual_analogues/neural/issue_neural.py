"""Issue the trained corrector from one physical observation and audit state/reset behavior."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from analogue import ID
from episode_data import Support
from fit_material import REFERENCES, banks, set_device
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from physical_metrics import rows
from projected_phase import short_issues
from residual_neural import ARMS, HERE, OUT, STRONG, Corrector, assemble, context, frame_context, slice_fields
from revision_data import ReferenceIssue


def restore(root,arm,step,variant):
    if variant=="initial":
        receipt=json.loads((root/"receipt.json").read_text())
        file=root/f"{arm}_{step}.pt"
        sha=receipt["weights"][arm]["weights"][str(step)]
    else:
        folder=HERE/"lead_balance"
        receipt=json.loads((folder/"receipt.json").read_text())
        file=folder/variant/f"{arm}_{step}.pt"
        sha=receipt["weights"][variant][arm]["weight"]
    assert digest(file)==sha
    model=Corrector().cuda().eval()
    model.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    return model


class Issue:
    def __init__(self,arm,variant,root=OUT/"42",step=720):
        self.arm=arm
        self.model=restore(root,arm,step,variant)
        self.reference=ReferenceIssue()
        self.support=Support()
        self.steps=[]

    @torch.inference_mode()
    def run(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not torch.isfinite(x).all():
            raise ValueError("expected finite [N,2,20,32,64] physical velocity histories")
        x=x.contiguous()
        configure()
        self.steps=[]
        handle=self.reference.native.native.net.net.register_forward_pre_hook(
            lambda _,args:self.steps.append(int(args[1][0])))
        try:
            refs=self.reference(x)
        finally:
            handle.remove()
        assert self.steps==[99,66,33,0] and self.reference.denoises==4*len(x)
        native_defaults()
        p=dict(x=x,support=short_issues(x,self.support),**refs)
        delta,_=self.model(*frame_context(p,self.arm,context(p)),self.arm)
        return refs[STRONG]+delta


def scores_check(out):
    files=[out/"physical_leads.csv.gz",*[HERE/"lead_balance"/f/"physical_leads.csv.gz" for f in ("plain","balanced")]]
    rec=json.loads((out/"receipt.json").read_text())
    for f in files:
        data=pd.read_csv(f,low_memory=False)
        assert set(data.arm)==set(ARMS+REFERENCES)
        assert not data.duplicated([*ID,"checkpoint","arm","lead"]).any()
        assert data.groupby([*ID,"checkpoint","arm"],dropna=False).lead.size().eq(20).all()
        expected=190*20*(len(REFERENCES)+len(ARMS))*data.checkpoint.nunique()
        assert len(data)==expected
        if f==files[0]:
            assert len(data)==rec["physical_rows"]
        for fig in f.parent.glob("*.png"):
            with Image.open(fig) as image:
                assert image.width*2==image.height*5
    assert rec["code"]==digest(HERE/"residual_neural.py")
    original=rec["weights"]
    assert len({v["batches_sha256"] for v in original.values()})==1
    assert len({v["params"] for v in original.values()})==1
    assert all(v["exact_zero_start"] and v["step3_state_grad"]>0 for v in original.values())
    balance=json.loads((HERE/"lead_balance"/"receipt.json").read_text())["weights"]
    assert len({v["same_updates_sha256"] for arm in balance.values() for v in arm.values()})==1
    for arm in ARMS:
        hashes=(balance[v][arm]["initial"] for v in balance)
        assert all(v==original[arm]["weights"]["360"] for v in hashes)


@torch.inference_mode()
def audit():
    out=OUT/"42"
    scores_check(out)
    cache,indices,_=banks()
    _,(h,hi)=assemble(cache,indices)
    s=context(h)
    all_fields={arm:frame_context(h,arm,s) for arm in ARMS}
    bad=dict(h,native=torch.full_like(h["native"],float("nan")))
    poisoned=frame_context(bad,"history_recurrent",context(bad))
    assert all(torch.equal(a,b) for a,b in zip(all_fields["history_recurrent"],poisoned))
    resets,online=[],[]
    primary=hi[hi.domain.eq("numerical_controlled_cylinder")]
    for variant in ("initial","balanced"):
        model=restore(out,"native_recurrent",720,variant)
        for rate,g in primary.groupby("rate"):
            ix=g.index.to_numpy()
            x,y,base=(h[k][ix] for k in ("x","y",STRONG))
            features=slice_fields(all_fields["native_recurrent"],ix)
            native,_=model(*features,"native_recurrent")
            reset,_=model(*features,"native_parallel")
            tags=g.to_dict("records")
            for mode,p in (("native_recurrent",base+native),("same_weight_reset",base+reset),(STRONG,base)):
                resets.extend(dict(z,variant=variant) for z in rows(tags,mode,p,y,base))
            run=Issue("native_recurrent",variant)
            live=run.run(x[:3])
            target=base[:3]+native[:3]
            drift=abs(float((live-y[:3]).square().mean()/(target-y[:3]).square().mean())-1)
            error=float((live-target).abs().max())
            assert drift<.008 and error<.004,(variant,rate,drift,error)
            timing=[]
            for k in range(5):
                torch.cuda.synchronize()
                t=perf_counter()
                q=run.run(x[:1])
                torch.cuda.synchronize()
                assert q.shape==(1,2,20,32,64) and q.isfinite().all()
                if k:
                    timing.append(1000*(perf_counter()-t))
            online.append(dict(variant=variant,rate=rate,checked_real_windows=3,steps=run.steps,
                               denoises_each=4,max_physical_field_drift=error,mse_drift=drift,
                               actual_batch_one_a100_ms=float(np.median(timing))))
    reset=pd.DataFrame(resets)
    reset.to_csv(out/"same_weight_reset.csv.gz",index=False)
    online=pd.DataFrame(online)
    online.to_csv(out/"online.csv",index=False)
    payload=dict(code=digest(Path(__file__)),real_online_windows=int(online.checked_real_windows.sum()),
                 reset_rows=len(reset),history_native_poison_invariance=True)
    # Record exact counts separately for the original screen and each continuation.
    s=json.loads((out/"receipt.json").read_text())
    c=json.loads((HERE/"lead_balance"/"receipt.json").read_text())
    payload["source_scores_verified"]=s["physical_rows"]+c["total_actual_physical_leads"]
    (out/"online.json").write_text(json.dumps(payload,indent=2)+"\n")
    print("Verified",payload["source_scores_verified"],"physical lead scores and",payload["real_online_windows"],
          "real live four-denoise replays.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",action="store_true")
    p.add_argument("--variant",choices=("initial","plain","balanced"),default="initial")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not (a.arm and a.observed and a.forecast):
            p.error("supply arm, observed .npy and forecast .npy")
        x=torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        one=x.ndim==4
        y=Issue(a.arm,a.variant).run(x[None] if one else x).cpu().numpy()
        np.save(a.forecast,y[0] if one else y)
