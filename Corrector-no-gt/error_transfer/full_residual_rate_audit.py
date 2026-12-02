"""Audit rebinning boundaries and replay actual draws for the three matched rate fits."""
from collections import Counter
import hashlib
import json
from types import SimpleNamespace

import numpy as np
import torch

from flow import records
from .data import ROOT
from .full_residual_rate import sample_cases, rebin


def audit():
    torch.manual_seed(83)
    units = []
    for q in (3,4,5):
        m = 5*q
        field = torch.randn(3,2,5*m,8,16, dtype=torch.float64, device="cuda")
        native = field.unflatten(2,(5,m)).mean(3)
        result = rebin(field,q)
        delta = float((result.unflatten(2,(5,20)).mean(3)-native).abs().max())
        assert delta < 1e-10 and torch.equal(rebin(torch.ones_like(field),q),torch.ones_like(result))
        gaps = []
        for j in range(1,5):
            changed = field.clone()
            changed[:,:,j*m:] += 100
            gaps.append(float((result[:,:,:j*20]-rebin(changed,q)[:,:,:j*20]).abs().max()))
        assert max(gaps)==0
        units.append(dict(rate=q/4,physical_windows=5,max_abs_mean_difference=delta,
                          max_prior_window_change=max(gaps)))
    states = [torch.load(ROOT/"weights"/f"full_residual_w32_temporal_direct_s42_decoderrate{k}prefix_resume.pt",
                         map_location="cpu") for k in ("matched","coupled","timing")]
    configs = [s["config"].copy() for s in states]
    for c in configs:
        c.pop("rate_mode")
        c.pop("variant")
    cfg = configs[0]
    assert all(c==cfg for c in configs)
    rng = np.random.default_rng(cfg["seed"])
    ds = SimpleNamespace(rows=records("train"))
    counts = Counter()
    digest = hashlib.sha256()
    for step,rows in enumerate(zip(*(s["progress"] for s in states)), start=1):
        a = rows[0]
        for b in rows:
            assert all(b[k]==a[k] for k in ("step","start_window","unroll","lr"))
        fraction = step/cfg["steps"]
        recent = 0 if fraction<=.12 else int(rng.integers(0,5 if fraction<=.32 else 10))
        assert min(recent,10-a["unroll"])==a["start_window"]
        for row in sample_cases(ds,rng,cfg["batch"]):
            assert row["start"]+55*max(4,row["quarters"])<=row["frames"]
            counts[row["quarters"]/4] += 1
            digest.update(f"{step} {row['file']} {row['start']} {row['quarters']}\n".encode())
    assert all(step==cfg["steps"]==len(s["progress"]) and rng.bit_generator.state==s["numpy_rng"] for s in states)
    out = dict(source_draws=dict(counts),draw_sha256=digest.hexdigest(),optimizer_updates=step,
               optimizer_sample_denoiser_calls=[s["backbone_sample_calls"] for s in states],
               extra_label_calls=[s["extra_label_calls"] for s in states],rebinning=units)
    (ROOT/"results/full_residual_rate_audit.json").write_text(json.dumps(out,indent=2)+"\n")
    print(out,flush=True)


if __name__=="__main__":
    audit()
