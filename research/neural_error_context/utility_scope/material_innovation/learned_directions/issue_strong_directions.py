"""Issue and verify a learned local increment on the prior strong direct point."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_material import REFERENCES, set_device
from flow import configure
from frozen_inputs import load_activity
from history_basis import native_defaults
from kinematics_data import digest
from learned_basis import ARMS, HERE, inputs
from projected_phase import short_issues
from recenter_directions import OUT, STRONG
from revision_data import ReferenceIssue
from train_directions import OBSERVATION_KEY, output, restore


class StrongIssue:
    def __init__(self, modes, root, seed, step):
        receipt = json.loads((root/str(seed)/"receipt.json").read_text())
        assert receipt["frozen_center"] == STRONG and receipt["model"] == digest(HERE/"learned_basis.py")
        self.reference = ReferenceIssue()
        self.helper = Support()
        self.models = {k:restore(root/str(seed),k,step,receipt["training"][k]["weights"][str(step)]) for k in modes}
        self.steps = []

    @torch.inference_mode()
    def __call__(self,x):
        if x.ndim != 5 or tuple(x.shape[1:]) != (2,20,32,64) or not x.isfinite().all():
            raise ValueError("expected finite physical velocity [N,2,20,32,64]")
        x = x.contiguous()
        configure()
        self.steps = []
        handle = self.reference.native.native.net.net.register_forward_pre_hook(
            lambda _,args:self.steps.append(int(args[1][0])))
        try:
            refs = self.reference(x)
        finally:
            handle.remove()
        assert self.steps == [99,66,33,0] and self.reference.denoises == 4*len(x)
        native_defaults()
        collection = dict(x=x,support=short_issues(x,self.helper),**refs)
        ids = np.arange(len(x))
        prediction = {k:refs[STRONG]+output(m,inputs(collection,ids,k),k)[0] for k,m in self.models.items()}
        return refs[STRONG],prediction


@torch.inference_mode()
def audit(root, seed, step):
    out = root/str(seed)
    stamp = json.loads((out/"receipt.json").read_text())
    initial = json.loads((HERE/"screen"/str(seed)/"receipt.json").read_text())
    assert stamp["fixed_scales"] == initial["fixed_scales"] and stamp["confirmation_opened"] == 0
    for arm in ARMS:
        mine, other = stamp["training"][arm],initial["training"][arm]
        for k in ("draws_sha256","presentations","params","updates"):
            assert mine[k] == other[k]
    raw = pd.read_csv(out/"physical_leads.csv.gz",low_memory=False)
    key = [*OBSERVATION_KEY,"checkpoint","arm"]
    coverage = raw.groupby(key,dropna=False).lead.agg(["size","min","max"])
    assert len(raw) == stamp["physical_records"] == 231840 and set(raw.arm) == set(ARMS+REFERENCES)
    assert not raw.duplicated(key+["lead"]).any()
    assert ((coverage["size"] == 20)&(coverage["min"] == 1)&(coverage["max"] == 20)).all()
    geometry = pd.read_csv(out/"window_geometry.csv.gz")
    assert len(geometry) == stamp["geometry_records"] == 828
    assert geometry.filter(like="__gram_error").abs().to_numpy().max() < 1e-3
    equal = geometry.filter(like="__matched_energy").to_numpy()
    rel = np.ptp(equal,axis=1)/np.maximum(equal.max(axis=1),1e-12)
    assert np.isfinite(equal).all() and rel.max() < 5e-7
    strong = raw[raw.arm.eq(STRONG)].groupby(key[:-1],dropna=False).mse.mean()
    g = geometry.set_index(key[:-1]).reindex(strong.index)
    assert np.allclose(strong,g.base,rtol=1e-5,atol=2e-9)
    for arm in ARMS:
        mse = raw[raw.arm.eq(arm)].groupby(key[:-1],dropna=False).mse.mean()
        assert np.allclose(mse,g[f"{arm}__actual_mse"],rtol=1e-5,atol=2e-9)
    bank, index, source = load_activity("development")
    bank["support"] = short_issues(bank["x"],Support())
    samples = []
    both = StrongIssue(ARMS,root,seed,step)
    for domain,panel in index[index.stratum.eq("transition")].groupby("domain"):
        ids = panel.index.to_numpy()[:3]
        x,y = (bank[k][ids] for k in ("x","y"))
        center, predicted = both(x)
        expected_center = bank[STRONG][ids]
        center_drift = (center-expected_center).abs().max().item()
        assert center_drift<.003
        for arm, model in both.models.items():
            d = output(model,inputs(bank,ids,arm),arm)[0]
            q = expected_center+d
            score_error = abs(float((predicted[arm]-y).square().mean()/(q-y).square().mean())-1)
            assert score_error<.006, (arm,domain,score_error)
            single = StrongIssue((arm,),root,seed,step)
            times = []
            for rep in range(4):
                torch.cuda.synchronize()
                t = perf_counter()
                _,p = single(x[:1])
                torch.cuda.synchronize()
                assert p[arm].isfinite().all()
                if rep:
                    times.append(1000*(perf_counter()-t))
            samples.append(dict(domain=domain,arm=arm,windows=len(ids),steps=list(both.steps),denoises_each=4,
                                anchor_max_drift=center_drift,corrected_max_drift=(predicted[arm]-q).abs().max().item(),
                                complete_mse_drift=score_error,batch_one_median_ms=float(np.median(times))))
    tab = pd.DataFrame(samples)
    tab.to_csv(out/"online.csv",index=False)
    stamp_ = dict(code=digest(Path(__file__)),receipt=digest(out/"receipt.json"), source=source,
                  window_arm_replays=int(tab.windows.sum()),unique_validated_physical_leads=len(raw),
                  max_matched_relative_energy_difference=float(rel.max()), confirmation_files_opened=0)
    (out/"online.json").write_text(json.dumps(stamp_,indent=2)+"\n")
    print("Verified strong-centered",len(raw),"actual lead scores and",tab.windows.sum(),
          "window-arm replays on the same four-denoise issue.",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--step",type=int,default=720)
    p.add_argument("--root",type=Path,default=OUT)
    p.add_argument("--audit",action="store_true")
    p.add_argument("arm",choices=ARMS,nargs="?")
    p.add_argument("observed",type=Path,nargs="?")
    p.add_argument("forecast",type=Path,nargs="?")
    a = p.parse_args()
    set_device()
    if a.audit:
        audit(a.root,a.seed,a.step)
    else:
        if not (a.arm and a.observed and a.forecast):
            p.error("supply arm, observed .npy and forecast .npy")
        x = torch.as_tensor(np.load(a.observed,allow_pickle=False),device="cuda",dtype=torch.float32)
        one = x.ndim == 4
        _,point = StrongIssue((a.arm,),a.root,a.seed,a.step)(x[None] if one else x)
        np.save(a.forecast,(point[a.arm][0] if one else point[a.arm]).cpu().numpy())
