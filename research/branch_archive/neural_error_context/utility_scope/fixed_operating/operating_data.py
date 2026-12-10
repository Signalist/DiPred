"""Fixed-condition physical moments for legal and privileged directional tests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import pandas as pd
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
REV = SCOPE / "reverse_observer"
sys.path[:0] = [str(SCOPE / "support_match"), str(SCOPE / "reverse_review"), str(REV)]
from evidence import Support
from issued import bundle, source_id, stream
from issue_spatial import SpatialIssue
from mix import ReverseMix
from state_data import file_hash
from support_span import span_projection, tiling
from fit_state import device

TRAIN = ("fit", "sim_fit", "train")
VALID = ("source_selection", "sim_validation", "valid")
ARMS = ("signed", "unsigned", "magnitude", "history")
DEPOT = Path(os.getenv("DIPRED_FIXED_OPERATING_CACHE", "/tmp/dipred-fixed-operating-v1"))
CONTROLS = ("native", "strong_direct", "history_center", "fforma6", "empirical", "ridge", "logit", "history_transition")
DIRECTIONS = ("native_raw", "native", "history", "shifted")
N = 7
COMMON = 9
EPS = 1e-15

def flat(x):
    return x.flatten(1)

def power(x):
    return flat(x).square().mean(-1)

def cosine(a, b):
    return ((flat(a) * flat(b)).mean(-1) / (power(a) * power(b)).clamp_min(EPS**2).sqrt()).clamp(-1, 1)

def dynamic(x):
    return x - x.mean(2, keepdim=True)

def windows(x):
    return flat(x)[:, None].double()

def centered_directions(center, fields, history_affine, native, alternate):
    basis = [fields[:, :, j] - center for j in range(4)] + [history_affine - center]
    raw = native - center
    other = alternate - center
    shifted = raw.roll((8, 16), (-2, -1))
    acts = dict(zip(DIRECTIONS, (raw, raw, other, shifted)))
    return basis, acts

def projected(basis, acts, flatten=windows):
    matrix = torch.stack([flatten(b) for b in basis], -1)
    ds = torch.stack([flatten(d) for d in acts.values()], -1)
    residual = span_projection(matrix, ds)
    energy = ds.square().mean(-2)
    re = residual.square().mean(-2)
    ratio = re / energy.clamp_min(EPS)
    orth = (matrix.transpose(-1,-2) @ residual).abs().amax()
    assert torch.isfinite(orth)
    return {k: residual[..., j] if k != "native_raw" else ds[..., j] for j, k in enumerate(acts)}, ratio

def forecast_cues(x, center, forecaster, action):
    changes = x.diff(dim=2)
    activity = power(changes[:, :, -4:])
    recent = changes[:, :, -4:].mean(2)
    earlier = changes[:, :, -8:-4].mean(2)
    late = x[:, :, -1] - x.mean(2)
    ds = action[:, :, :4].mean(2)
    difference = forecaster[:, :, :4].mean(2) - x[:, :, -1]
    diff_early = (forecaster[:, :, 3] - forecaster[:, :, 0]) / 3
    phase_late = (action[:, :, 7] - action[:, :, 3]) / 4
    sd = power(dynamic(x)).clamp_min(EPS)
    mm = lambda t: flat(t).mean(-1)
    decay = torch.arange(1, 5, device=x.device, dtype=x.dtype)[None, None, :, None, None]
    log = lambda a: a.clamp_min(EPS).log()
    common = (
        log(activity), log(sd), log(power(earlier)), cosine(recent, earlier), log(power(late)),
        log(power(action)), log(power(dynamic(action))), log(power(difference)), log(power(diff_early)),
    )
    sign = (
        cosine(ds, recent), cosine(ds, earlier), cosine(difference, recent), cosine(diff_early, recent),
        cosine(phase_late, earlier), cosine(action[:, :, :4], recent[:, :, None] * decay),
        mm(action) / power(action).clamp_min(EPS).sqrt(),
    )
    assert len(common) == COMMON and len(sign) == N
    return torch.stack(common + sign, -1)

def metric_vector(value):
    return torch.stack(
        (value.square(), dynamic(value).square(), value.mean(2, keepdim=True).square().expand_as(value),
         F.pad(value[:, :, 1:] - value[:, :, :-1], (0, 0, 0, 0, 1, 0)).square(),
         F.pad(value[:, :, 4:] - value[:, :, :-4], (0, 0, 0, 0, 4, 0)).square()),
        1,
    ).mean((2,4,5))

def moments(e, d):
    b = metric_vector(e)
    energy = metric_vector(d)
    dot = (b + energy - metric_vector(e-d)) * .5
    return torch.stack((b, energy, dot), dim=1)

def oracle(e, d):
    en = d.square().mean(-1)
    dot = (e*d).mean(-1)
    a = (dot/en.clamp_min(EPS)).clamp(-1, 1)
    benefit = 2*a*dot-a.square()*en
    avg = lambda t: t.flatten(1).mean(-1)
    return torch.stack((avg(en), avg(dot), avg(2*dot-en),
                        avg(benefit), avg(torch.where(a<0,benefit,0))), -1)

class Components:
    def __init__(self, diagnostics=False):
        self.hist = SpatialIssue("history")
        self.aux = Support()
        self.mix = {key:ReverseMix("expanded",key) for key in ("ridge","logit")} if diagnostics else {}

    def causal(self, x, fields, native):
        center = self.hist.from_fields(x, fields)
        history_affine = self.hist.center(x, fields)
        alternate = self.aux.transition(x, 20)
        lin, raw = centered_directions(center, fields, history_affine, native, alternate)
        qs, ratio = projected(lin, raw)
        fields_dir = {k: d.reshape_as(x).float() for k, d in qs.items()}
        original = forecast_cues(x,center,native,fields_dir["native"])
        history = forecast_cues(x,center,alternate,fields_dir["history"])
        gen = dict(signed=original, unsigned=torch.cat((original[:, :COMMON],original[:, COMMON:].abs()),-1),
                   magnitude=torch.cat((original[:, :COMMON],torch.zeros_like(original[:, COMMON:])),-1), history=history)
        return center,fields_dir,gen,lin,raw,ratio,alternate

    def record(self, x, fields, b, v, y, diagnostics):
        h, ds, cues, lin, raw, ratio, alternate = self.causal(x, fields, b)
        err = y-h
        vars = {key: moments(err,ds[key if key == "history" else "native"]) for key in ARMS}
        out = dict(cues=torch.stack([cues[k] for k in ARMS],1), moments=torch.stack([vars[k] for k in ARMS],1))
        if not diagnostics:
            return out
        ctr = [b,v,h,fields[:,:,0],fields[:,:,1],*[m.from_fields(x,fields) for m in self.mix.values()],alternate]
        out["reference"] = torch.stack([metric_vector(y-p) for p in ctr],1)
        dims = {}
        for tag, mapper in (("window",windows),("local",lambda t:tiling(t).double()),
                            ("dynamic",lambda t:windows(dynamic(t)))):
            qs, proportions = projected(lin,raw,mapper)
            err = mapper(y-h)
            actions = torch.stack([oracle(err,q) for q in qs.values()],1)
            dims[tag] = torch.cat((actions, proportions.flatten(1,-2).mean(1)[...,None]),-1)
        out["oracle"] = torch.stack(list(dims.values()),1)
        # A nonzero lawful coefficient must match direct dense scoring to floating precision.
        a = .23
        s = vars["signed"]
        dense = metric_vector(y-(h+a*ds["native"]))
        assert torch.allclose(dense,s[:,0]+a*a*s[:,1]-2*a*s[:,2],rtol=1e-4,atol=7e-8)
        return out

def lock(role):
    paths = [Path(__file__), REV / "spatial_history_42_1200.pt",
             REV / "expanded_hist_affine_42_1200.pt", SCOPE / "history_state/history.pt",
             SCOPE / "support_match/support_span.py", SCOPE / "history_state/transition.py",
             SCOPE / "reverse_review/expanded_ridge.pt", SCOPE / "reverse_review/expanded_logit.pt"]
    upstream = source_id(role)
    return dict(upstream=upstream, file_hash={p.name:file_hash(p) for p in paths})

def index(path):
    d = torch.load(path,map_location="cpu")
    return d

@torch.inference_mode()
def extract(role):
    DEPOT.mkdir(parents=True,exist_ok=True)
    ident = lock(role)
    slug = hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:18]
    path = DEPOT / f"{role}_{slug}.pt"
    if path.exists():
        a = index(path)
        assert a["identity"] == ident
        return a
    tray = bundle(role)
    assert tray["source"] == ident["upstream"]
    x,z,y = tray["data"]
    meta = tray["rows"]
    net = Components(role in VALID)
    out = []
    i = 0
    key = ["domain","file","origin"]
    for raw, rows in stream(role):
        end = i + len(rows)
        idx = slice(i,end)
        assert torch.equal(x[idx],raw["x"]) and torch.equal(y[idx],raw["y"])
        assert [[r[k] for k in key] for r in meta[idx]] == [[r[k] for k in key] for r in rows]
        n = len(rows)
        for k in range(0,n,8):
            selection = slice(i+k, i+min(n,k+8))
            a = slice(k,k+8)
            tensors = (x[selection], z[selection], raw["b"][a], raw["v"][a], y[selection])
            run = net.record(*[t.cuda() for t in tensors], diagnostics=role in VALID)
            out.append({k:f.cpu() for k,f in run.items()})
        i = end
    assert i == len(meta)
    values = {k:torch.cat([r[k] for r in out]) for k in out[0]}
    a = dict(identity=ident,meta=meta,**values)
    temp = path.with_suffix(f".{os.getpid()}.part")
    torch.save(a,temp)
    temp.replace(path)
    note = dict(identity=ident, windows=i, cache=path.name, sha=file_hash(path))
    (HERE / f"{role}_identity.json").write_text(json.dumps(note,indent=2)+"\n")
    print(role,i,flush=True)
    return a

if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("roles",choices=TRAIN+VALID,nargs="+")
    args = a.parse_args()
    device()
    for role in args.roles:
        extract(role)
