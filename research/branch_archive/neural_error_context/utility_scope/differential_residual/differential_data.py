"""Prepare strictly observed errors and one frozen forecast, preserving registered windows."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
SCOPE = HERE.parent
REV = SCOPE / "reverse_observer"
sys.path[:0] = [str(SCOPE / "fixed_operating"), str(SCOPE / "support_match"),
                str(SCOPE / "reverse_review"), str(REV)]
from operating_data import TRAIN, VALID, source_id, bundle, stream, Support, device, file_hash
from issue_spatial import SpatialIssue
from mix import ReverseMix
from differential_model import kinematics

DEPOT = Path(os.getenv("DIPRED_DIFFERENTIAL_CACHE", "/tmp/dipred-differential-residual-v1"))


def scale_history(x):
    mean = x.mean(2, keepdim=True)
    size = (x - mean).square().mean((1, 2, 3, 4), keepdim=True).clamp_min(1e-12).sqrt()
    return mean, size


def velocity_memory(support, x):
    records = []
    for stop in (8, 12, 16):
        prefix = x[:, :, :stop].contiguous()
        avg, sd = scale_history(prefix)
        h, variants = support.forecasts(prefix)
        forecasts = torch.stack((h, variants[:, :, 0]), 1)
        last = prefix[:, :, -1]
        pos = ((last - avg[:, :, 0])/sd[:, :, 0]).asinh()
        motion = ((last - prefix[:, :, -5])/sd[:, :, 0]).asinh()
        errors = (x[:, None, :, stop:stop+4] - forecasts)/sd[:, None]
        signed = errors.mean(3)
        age = errors[:, :, :, 2:].mean(3) - errors[:, :, :, :2].mean(3)
        tendency = (forecasts.mean(3) - last[:, None])/sd[:, :, 0][:, None]
        q = torch.stack((pos, motion), 1).flatten(1,2)[:, None].expand(-1, 2, -1, -1, -1)
        record = torch.cat((q, tendency.asinh(), signed.asinh(), age.asinh(), kinematics(signed, 2).asinh()), 2)
        records.append(record)
    return torch.stack(records, 1)


def to_leads(field):
    return field.transpose(1, 2).contiguous()


def output_cues(x, fields, b, center):
    n, _, leads, h, w = center.shape
    mean, scale = scale_history(x)
    last = x[:, :, -1:]
    obs = (x - mean) / scale
    hist = torch.cat((obs.asinh().flatten(1,2), (mean/scale).asinh()[:, :, 0],
                      scale.log()[:, :, 0].expand(-1,-1,h,w),kinematics(obs[:,:, -1]).asinh()), 1)

    def changes(p):
        return torch.cat((p[:, :, 0:1] - last, p.diff(dim=2)),2)

    def build(p):
        return to_leads(((p-last)/scale).asinh()), to_leads((changes(p)/scale).asinh())

    state,bands = [torch.cat([build(fields[:, :, j])[i] for j in range(7)], 2) for i in range(2)]
    lead = torch.linspace(0,1,leads,device=x.device,dtype=x.dtype)[None,:,None,None,None]
    lead = lead.expand(n,-1,-1,h,w)
    physics = to_leads(kinematics((center-last)/scale).asinh())
    future = torch.cat((state,bands,*build(b),*build(center),physics,lead), 2)
    return hist.half(), future.half(), scale


def history_fields(z):
    return z[:, :, [0, 1, 2, 3, 3, 2, 1]]


class FrozenContexts:
    def __init__(self, arms=("full", "history")):
        self.support = Support()
        self.history = SpatialIssue("history") if "history" in arms else None
        self.ridge = ReverseMix("expanded", "ridge") if "full" in arms else None
        self.arms = arms

    @torch.inference_mode()
    def caches(self, x, fields, b):
        memory = velocity_memory(self.support, x).half()
        views = {}
        if self.ridge is not None:
            center = self.ridge.from_fields(x, fields)
            views["full"] = (*output_cues(x, fields, b, center), center)
        if self.history is not None:
            fields = history_fields(fields)
            center = self.history.from_fields(x, fields)
            views["history"] = (*output_cues(x, fields, fields[:, :, 2], center), center)
        return memory, views


def identity(role):
    paths = [Path(__file__), HERE / "differential_model.py", SCOPE / "support_match/evidence.py",
             SCOPE / "history_state/transition.py", SCOPE / "history_state/history.pt",
             SCOPE / "reverse_review/expanded_ridge.pt", REV / "expanded_hist_affine_42_1200.pt",
             REV / "spatial_history_42_1200.pt", REV / "expanded_affine_42_1200.pt",
             REV / "reverse_expanded.pt", SCOPE / "reverse_review/mix.py",
             SCOPE / "shadow_operator/shadow_data.py", SCOPE.parent / "combination/multi/combine_fforma6.json"]
    return dict(upstream=source_id(role), files={p.name:file_hash(p) for p in paths})


@torch.inference_mode()
def prepare(role):
    DEPOT.mkdir(parents=True,exist_ok=True)
    ident = identity(role)
    code = hashlib.sha256(json.dumps(ident,sort_keys=True).encode()).hexdigest()[:18]
    path = DEPOT/f"{role}_{code}.pt"
    if path.exists():
        data = torch.load(path,map_location="cpu")
        assert data["identity"] == ident
        return data
    p = bundle(role)
    assert p["source"] == ident["upstream"]
    obs,fields,y = p["data"]
    meta = p["rows"]
    forms = {k:[] for k in ("memory","hist","scale","issue","history_issue","ridge","history")}
    f = FrozenContexts()
    offset = 0
    for raw,rows in stream(role):
        n = len(rows)
        allx = slice(offset, offset + n)
        assert torch.equal(raw["x"],obs[allx]) and torch.equal(raw["y"],y[allx])
        assert rows == meta[allx]
        for start in range(0,n,8):
            sl = slice(offset + start, min(offset + n, offset + start + 8))
            o,z,b = obs[sl].cuda(),fields[sl].cuda(),raw["b"][start:start+8].cuda()
            support, views = f.caches(o,z,b)
            h,q,s,r = views["full"]
            h0,q0,s0,r0 = views["history"]
            assert torch.equal(h,h0) and torch.equal(s,s0)
            for name,tensor in zip(forms,(support,h,s,q,q0,r,r0)):
                assert torch.isfinite(tensor).all(),name
                forms[name].append(tensor.cpu())
        offset += n
    assert offset == len(meta)
    data = dict(identity=ident, meta=meta, y=y, **{k:torch.cat(v) for k,v in forms.items()})
    tmp = path.with_suffix(f".{os.getpid()}.part")
    torch.save(data,tmp)
    tmp.replace(path)
    summary = dict(role=role, cache=path.name, sha=file_hash(path), windows=offset, identity=ident)
    (HERE/f"{role}_identity.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(role,offset,flush=True)
    return data


def minibatch(data, idx, arm):
    pure = arm == "history"
    names = ("hist", "memory", "history_issue" if pure else "issue", "history" if pure else "ridge", "scale")
    features = tuple(data[k][idx].cuda(non_blocking=True).float() for k in names)
    return features, data["y"][idx].cuda(non_blocking=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("roles", choices=TRAIN + VALID, nargs="+")
    args = a.parse_args()
    device()
    for role in args.roles:
        prepare(role)
