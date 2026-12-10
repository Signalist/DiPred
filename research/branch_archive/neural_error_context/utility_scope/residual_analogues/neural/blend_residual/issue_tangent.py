"""Issue a 20-lead midpoint-orthogonal correction through one native forecast."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from PIL import Image

from episode_data import Support
from fit_anchor_factor import OUT as ANCHORS, design, registry, restore
from fit_material import set_device
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from learned_basis import HISTORY
from neural_frozen_archive import NEURAL
from projected_phase import short_issues
from residual_neural import STRONG
from revision_data import ReferenceIssue
from tangent_blend import ARMS, HERE, OUT, SEED, basis, check, endpoints, orthogonal, query


class Issue:
    def __init__(self,arm):
        anchor=json.loads((ANCHORS/"receipt.json").read_text())
        fit=json.loads((OUT/"receipt.json").read_text())
        x=anchor["training"][str(SEED)]["history_base_history"]
        self.x=restore(ANCHORS/str(SEED)/"history_base_history.pt",x["weights"])
        b=anchor["source_issued_head_weights"][str(SEED)]["native_recurrent"]
        self.n=restore(NEURAL/b["path"],b["sha256"])
        self.model=restore(OUT/f"{arm}_720.pt",fit["training"][arm]["weights"]["720"])
        self.arm=arm
        self.issue=ReferenceIssue()
        self.support=Support()
        self.steps=[]

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim!=5 or tuple(x.shape[1:])!=(2,20,32,64) or not torch.isfinite(x).all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        x=x.contiguous()
        configure()
        self.steps=[]
        lock=self.issue.native.native.net.net.register_forward_pre_hook(
            lambda _,args:self.steps.append(int(args[1][0])))
        try:
            fields=self.issue(x)
        finally:
            lock.remove()
        assert self.steps==[99,66,33,0] and self.issue.denoises==4*len(x)
        native_defaults()
        bank=dict(x=x,support=short_issues(x,self.support),**fields)
        prepared=design(bank)
        a=self.x(*prepared["history_recurrent"],"history_recurrent")[0]+bank[HISTORY]
        b=self.n(*prepared["native_recurrent"],"native_recurrent")[0]+bank[STRONG]
        d=self.model(*prepared[query(self.arm)],self.arm)[0]
        u=basis(b,a)
        result=orthogonal(d,u)
        assert check(result,u)<3e-5
        return (a+b)*.5+result


@torch.inference_mode()
def audit():
    lock=json.loads((OUT/"receipt.json").read_text())
    assert lock["code"]==digest(HERE/"tangent_blend.py")
    assert len(pd.read_csv(OUT/"true_physical_leads.csv.gz",low_memory=False))==lock["true_leads"]==57120
    assert len(pd.read_csv(OUT/"equal_energy_physical_leads.csv.gz",low_memory=False))==lock["equal_energy_leads"]==13440
    figs=list(OUT.glob("*.png"))
    assert len(figs)==8
    for item in figs:
        with Image.open(item) as graph:
            assert graph.width*2==graph.height*5
    bank,idx,previous,*_=registry()
    anchor=json.loads((ANCHORS/"receipt.json").read_text())
    _,_,base,u=endpoints(bank,anchor,previous)
    f=design(bank)
    verified=[]
    for arm in ("native_recurrent","history_recurrent"):
        runtime=Issue(arm)
        for rate,g in idx.groupby("rate"):
            ids=g.index.to_numpy()[:3]
            x=bank["x"][ids]
            d=runtime.model(*(p[ids] for p in f[query(arm)]),arm)[0]
            cache=base[ids]+orthogonal(d,u[ids])
            issued=runtime(x)
            diff=float((issued-cache).abs().max())
            rel=float((issued-cache).square().mean().sqrt()/cache.square().mean().sqrt())
            assert diff<.005 and rel<.01,(arm,rate,diff,rel)
            durations=[]
            for n in range(4):
                torch.cuda.synchronize()
                s=perf_counter()
                xhat=runtime(x[:1])
                torch.cuda.synchronize()
                assert xhat.shape==(1,2,20,32,64) and xhat.isfinite().all()
                if n:
                    durations.append(1000*(perf_counter()-s))
            verified.append(dict(arm=arm,rate=rate,num_windows=len(ids),four_denoises=runtime.steps,max_field_drift=diff,
                                 rms_relative_drift=rel,batch_one_p50_ms=float(np.median(durations))))
    pd.DataFrame(verified).to_csv(OUT/"online.csv",index=False)
    stamp=dict(code=digest(Path(__file__)),training_receipt=digest(OUT/"receipt.json"),
               windows_with_real_live_issue=sum(r["num_windows"] for r in verified),
               offline_physical_leads=lock["true_leads"],independent_confirmation_opened=0)
    (OUT/"online_receipt.json").write_text(json.dumps(stamp,indent=2)+"\n")
    print("Verified the projected NumPy issuance path on",stamp["windows_with_real_live_issue"],"real windows.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--audit",action="store_true")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observation",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    a=p.parse_args()
    set_device()
    if a.audit:
        audit()
    else:
        if not all((a.arm,a.observation,a.forecast)):
            p.error("supply arm, physical observation .npy and forecast .npy")
        x=torch.as_tensor(np.load(a.observation,allow_pickle=False),device="cuda",dtype=torch.float32)
        scalar=x.ndim==4
        y=Issue(a.arm)(x[None] if scalar else x).cpu().numpy()
        np.save(a.forecast,y[0] if scalar else y)
