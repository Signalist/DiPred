"""Release registered development windows in order and attach physical time."""
from collections import defaultdict
from types import SimpleNamespace

import h5py
import numpy as np
import torch

from research.corrector.run import sha
from research.corrector_residual_feedback.data import LABELS,write_tensor
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json,tensor_sha

from .protocol import OUT


def add_times(study,data):
    times = {}
    for file in {r["file"] for r in data.cases}:
        with h5py.File(study.triplets.source.raw/file,"r") as f:
            time = np.asarray(f["t"]).reshape(-1)
            assert len(time) == f["u"].shape[0] and np.isfinite(time).all() and (np.diff(time)>0).all()
            times[file] = time
    data.cases = [dict(r, physical_issue=float(times[r["file"]][r["start"]+19]),
                       physical_target_start=float(times[r["file"]][r["start"]+20]),
                       physical_target_end=float(times[r["file"]][r["start"]+39])) for r in data.cases]
    return data


@torch.inference_mode()
def expanded_development(study,original):
    plan = read_json(OUT/"development_expansion.json")
    raw = study.triplets.source
    existing = {}
    for i,case in enumerate(original.cases):
        file,start = case["file"],case["start"]
        existing[file,start] = original.x[i],original.p[i]
        existing[file,start-20] = original.previous_x[i],original.previous_p[i]
    groups = defaultdict(list)
    for row in plan["rows"]:
        groups[row["file"]].append(row)
    fields = defaultdict(list)
    releases = []
    cache = study.cache/"expanded_native"
    cache.mkdir(exist_ok=True)
    labels = []
    def capture(_,args):
        if not labels:
            assert not torch.count_nonzero(args[0])
        assert args[0].shape[0]==1
        labels.append(int(args[1].item()))
    hook = raw.backbone.net.register_forward_pre_hook(capture)
    try:
        for file,cases in groups.items():
            first,last = cases[0]["start"]-20,cases[-1]["start"]+40
            with h5py.File(raw.raw/file,"r") as handle:
                assert handle["u"].shape[0] == cases[0]["frames"]
                raw_fields = np.stack([handle[c][first:last,::2,::2] for c in ("u","v")]).astype(np.float32)
            sequence = torch.from_numpy(raw_fields).to(original.p.device)
            assert torch.isfinite(sequence).all()
            for start in [first,*(r["start"] for r in cases)]:
                x = sequence[:,start-first:start-first+20]
                signature = dict(backbone=raw.identity,x=tensor_sha(x),labels=LABELS,noise="zero")
                path = cache/f"{file}_{start}.pt"
                if (file,start) in existing:
                    old,forecast = existing[file,start]
                    assert torch.equal(old,x)
                    reused = "certified original"
                elif path.is_file() and path.with_suffix(".json").is_file():
                    proof = read_json(path.with_suffix(".json"))
                    assert proof["signature"] == signature and proof["file_sha256"] == sha(path)
                    forecast = torch.load(path,map_location=x.device,weights_only=True)
                    reused = "expanded single path"
                else:
                    labels.clear()
                    mean,std = study.norm["mean"],study.norm["std"]
                    forecast = (raw.backbone.rollout((x[None]-mean)/std,seed=500000,sign=0)*std+mean)[0]
                    assert labels == LABELS
                    write_tensor(path,forecast.cpu())
                    atomic_json(path.with_suffix(".json"),dict(signature=signature,file_sha256=sha(path)))
                    reused = "expanded single path"
                assert forecast.shape == x.shape and torch.isfinite(forecast).all()
                existing[file,start] = x,forecast
                releases.append(dict(file=file,start=start,source=reused,forecast_sha256=tensor_sha(forecast),**signature))
            for row in cases:
                start = row["start"]
                x,p = existing[file,start]
                px,pp = existing[file,start-20]
                y = sequence[:,start-first+20:start-first+40]
                for key,value in zip(("x","p","y","previous_x","previous_p"),(x,p,y,px,pp)):
                    fields[key].append(value)
                fields["cases"].append(row)
    finally:
        hook.remove()
    assert fields["cases"] == plan["rows"]
    atomic_json(OUT/"development_native.json",dict(releases=releases))
    return add_times(study,SimpleNamespace(**{k:v if k=="cases" else torch.stack(v) for k,v in fields.items()}))
