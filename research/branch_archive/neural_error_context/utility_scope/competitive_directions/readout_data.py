"""Legal projected-direction features and separately marked future-error targets."""
import hashlib
import json
from pathlib import Path

import torch

from direction_data import CAD, by_ref, device, prepare, subsets, tiles
from episode_data import prepare_episode
from fit_probe import FIT, VALID
from kinematics_data import digest, observed
from score_directions import COMPARISONS, HERE, LIBRARY, STATE, dot, norm, projected
from causal_state import ResidualState, state_inputs
from strong_center import ANCHOR, centered

CENTERS = ("ordinary_logit", "strong_state")
CACHE = Path("/tmp/dipred-competitive-direction-v1")


def frozen_state():
    p = STATE / "state_carry_42_1800.pt"
    w = torch.load(p, map_location="cpu")
    model = ResidualState(w["width"], "state_carry").cuda().eval().requires_grad_(False)
    model.load_state_dict(w["weight"])
    return model


def proposal_space(x, center, h, refs, cross, phys):
    history = [h-center] + [refs[k]-center for k in LIBRARY]
    space = []
    for direction in history:
        space.append(projected(direction, space)[0])
    raw = refs["native"] - center
    native, _ = projected(raw, space)
    tendency = raw-torch.cat((raw[:, :1],raw[:, :-1]),1)
    shift = x[:, -1:] - x[:, -5:-4]
    proposal = dict(aligned=tendency, spatial=tendency.roll((1,2),dims=(2,3)),
                    time_reversed=tendency.flip((1,)), history=shift.expand_as(raw))
    axes = {name: projected(v, space + [native]) for name,v in proposal.items()}
    jointly_active = torch.stack([a for _,a in axes.values()]).all(0)
    axes = {name:d*jointly_active for name,(d,_) in axes.items()}
    features = [phys, cross]
    # All arms see the same signed relations, including those of their alternative axes.
    moment = lambda z: z[:,0,...,0]
    temporal = (x[:, -1:] - x[:, -2:-1], shift,
                x[:, -5:-4] - x[:, -9:-8], x[:, -1:] - x[:, -10:].mean(1,keepdim=True))
    context = (*temporal, center-x[:, -1:], h-center, raw)
    for d in (native, *axes.values()):
        feat = []
        for q in context:
            q = q.expand_as(d)
            feat.append(moment(dot(d, q) / norm(q).clamp_min(2e-7)))
        features.append(torch.stack(feat,dim=-1))
    for v in (raw,tendency,h-center, center-x[:, -1:]):
        features.append(moment(norm(v)).log1p()[...,None])
    return native, axes, torch.cat(features, -1)


def batches(role, net):
    raw = prepare(role)
    selection = subsets(raw, role)
    p = centered(role)
    support = prepare_episode(role)
    assert [raw["meta"][i] for i in selection] == p["meta"] == support["meta"]
    n = len(selection)
    for i in range(0,n,16):
        j = slice(i,i+16)
        x = raw["x"][selection[j]].cuda()
        X = tiles(x)
        refs = {k:tiles(v) for k,v in by_ref(raw["refs"][selection[j]].cuda()).items() if k != "linear"}
        vals = {k:p[k][j].cuda() for k in ("h","y","unit","mag","odd","u")}
        H = vals["h"]
        old = H + net(*state_inputs(vals,slice(None),"state_carry"))
        phys, persist, _, _ = observed(x)
        cross = support["cross"][j].cuda().reshape(len(x),6,4,4,8,4).mean(2).movedim(1,3).reshape(len(x),4,8,24)
        phys = torch.cat((phys,persist),-1)
        scale = vals["unit"][:, :1, :, :, None]
        feature = {}
        for label, center in zip(CENTERS,(refs["ordinary_logit"],old)):
            u, directions, info = proposal_space(X,center,H,refs,cross,phys)
            feature[label] = (center,u,directions,info)
        yield p["meta"][j], vals["y"], scale, feature


def cache_identity(role):
    return dict(code=digest(Path(__file__)), original_directions=digest(HERE/"score_directions.py"),
                source=digest(CAD/f"{role}_identity.json"), anchor=digest(ANCHOR),
                state=digest(STATE/"state_carry_42_1800.pt"), native_calls=0,
                observed_support=digest(HERE.parent/"direction_adaptation"/f"{role}_identity.json"))


@torch.inference_mode()
def load_data(role, net):
    identity = cache_identity(role)
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    dest = CACHE/f"{role}_{key}.pt"
    if dest.exists():
        return torch.load(dest,map_location="cpu")
    meta = []
    storage = {}
    for rows,y,scale,states in batches(role,net):
        meta += rows
        for label,(center,u,directions,info) in states.items():
            residual = y-center
            physical_risk = residual.square().mean((1,2,3,4))
            target = torch.stack([dot(residual,d)[:,0,...,0] for d in (u,*directions.values())],-1)
            norms = torch.stack([norm(d).square()[:,0,...,0] for d in (u,*directions.values())],-1)
            arrays = dict(risk=physical_risk, feat=info, target=target,
                          norm=norms, scale=scale[:,0,...,0])
            for k,v in arrays.items():
                assert torch.isfinite(v).all(), (role,label,k)
                storage.setdefault(f"{label}_{k}",[]).append(v.cpu())
    data = dict(meta=meta, identity=identity,**{k:torch.cat(v) for k,v in storage.items()})
    temp = dest.with_suffix(".part")
    torch.save(data,temp)
    temp.replace(dest)
    print(role,len(meta),flush=True)
    return data


if __name__ == "__main__":
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    model = frozen_state()
    for role in FIT + VALID:
        load_data(role,model)
