"""Issue four observation-internal diagnostic frames from a real sixteen-frame prefix."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch

from fit_family import ARMS, FAMILIES, HERE, load_head, pack, validation_plan
from kinematics_data import device, digest
from observed_data import Families, build


def family_ids(fold, support, peer):
    plan = [FAMILIES.index(v) for v in (fold, support, peer)]
    if len(set(plan)) != len(plan):
        raise ValueError("query, support and peer must be three distinct auxiliary families")
    return plan


class Issue:
    def __init__(self, root, query, arm, auxiliary=None):
        self.arm = arm
        self.query = query
        self.auxiliary = Families() if auxiliary is None and arm!="history" else auxiliary
        fit = json.loads((root/"fit.json").read_text())
        step = fit["steps"]
        saved = "history" if arm=="history" else query
        weight = root/saved/f"{arm}_{step}.pt"
        assert digest(weight)==fit["training"][saved][arm]["weights"][str(step)]
        self.model = load_head(weight)

    @torch.inference_mode()
    def from_cached(self, prefix, forecasts, support, peer):
        assert prefix.ndim==5 and tuple(prefix.shape[1:])==(2,16,32,64)
        ids = torch.arange(len(prefix),device=prefix.device)
        plan = torch.tensor(family_ids(self.query,support,peer),device=prefix.device).expand(len(prefix),-1)
        features, centre, withheld, scale = pack(dict(x=prefix,forecast=forecasts),ids,plan,self.arm)
        assert withheld.shape[2]==0
        with torch.autocast("cuda",dtype=torch.bfloat16):
            correction,_ = self.model(features)
        return centre+scale*correction

    @torch.inference_mode()
    def __call__(self,prefix,support,peer):
        forecasts = None
        if self.arm!="history":
            forecasts = torch.stack([self.auxiliary.issue(prefix[:, :, :c]) for c in (8,12,16)],dim=1)
        return self.from_cached(prefix,forecasts,support,peer)


@torch.inference_mode()
def audit(root):
    aux = Families()
    pool,index,receipt = build("activity_development",aux)
    checks = []
    for fold,name in enumerate(FAMILIES):
        plan = validation_plan(len(index),fold,"held",179)
        for arm in ("signed","disagreement","motion","history"):
            model = Issue(root,name,arm,aux)
            for ix in (0,len(index)//2,-1):
                rol = (ix+len(index))%len(index)
                q,s,p = (FAMILIES[j] for j in plan[rol].tolist())
                assert q==name
                prefix = pool["x"][rol:rol+1,:,:16].contiguous()
                expected = model.from_cached(prefix,pool["forecast"][rol:rol+1],s,p)
                torch.cuda.synchronize()
                start = time.perf_counter()
                actual = model(prefix,s,p)
                torch.cuda.synchronize()
                latency = 1000*(time.perf_counter()-start)
                assert actual.shape==expected.shape==(1,2,4,32,64) and actual.isfinite().all()
                difference = float((actual-expected).abs().max())
                assert difference<7e-4, (name,arm,difference)
                true = pool["x"][rol:rol+1,:,16:]
                error = float((actual-true).square().mean())
                cached = float((expected-true).square().mean())
                row = index.iloc[rol]
                checks.append(dict(query=name,support=s,peer=p,arm=arm,domain=row.domain,file=row.file,
                                   origin=int(row.origin),native_calls=0,actual_mse=error,cached_mse=cached,
                                   max_field_difference=difference,runtime_ms=latency))
    pd.DataFrame(checks).to_csv(root/"online.csv",index=False)
    info = dict(windows=len(checks),data_identity=receipt["sha256"],entry_code=digest(Path(__file__)),
                predictions_use_actual_prefix_only=True,native_calls=0)
    (root/"online.json").write_text(json.dumps(info,indent=2)+"\n")
    print("Verified",len(checks),"live observed-prefix issues, with zero Native calls.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",default=HERE/"screen"/"42",type=Path)
    p.add_argument("--query",default="transport",choices=FAMILIES)
    p.add_argument("--support",default="trend",choices=FAMILIES)
    p.add_argument("--peer",default="fforma",choices=FAMILIES)
    p.add_argument("--arm",choices=(*ARMS,"history"),default="signed")
    p.add_argument("--audit",action="store_true")
    p.add_argument("prefix",nargs="?",type=Path)
    p.add_argument("forecast",nargs="?",type=Path)
    a = p.parse_args()
    device()
    torch.backends.cudnn.allow_tf32 = True
    if a.audit:
        audit(a.root)
        return
    if not a.prefix or not a.forecast:
        p.error("prefix and forecast paths are required outside audit mode")
    x = torch.from_numpy(np.load(a.prefix,allow_pickle=False)).cuda().float()
    single = x.ndim==4
    if single:
        x = x[None]
    if x.ndim!=5 or tuple(x.shape[1:])!=(2,16,32,64) or not x.isfinite().all():
        p.error("expected physical observed velocities [2,16,32,64] or [N,2,16,32,64]")
    y = Issue(a.root,a.query,a.arm)(x,a.support,a.peer).cpu().numpy()
    np.save(a.forecast,y[0] if single else y)


if __name__=="__main__":
    main()
