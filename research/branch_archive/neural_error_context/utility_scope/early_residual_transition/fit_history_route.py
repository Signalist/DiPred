"""Refit an equal-capacity staged prediction path using observed history only."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from audit_coverage import write
from block_data import assemble
from build_relative_source import OUT as FOLDED, fold_draws
from causal_transport import CausalHead, fit
from continuous_head import ContinuousPacket
from fit_block_state import SEEDS
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted, output_rows
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from prepare_initial_field import OUT as NATIVE_FIRST_FOLDS, moments, profile, model_from
from probe_observability import OUT as NATIVE_FIRST, optimize, score
from state_head import pack
from strict_motion import MOTION

from fit_local_transition import HERE, STAGES

OUT = HERE / "history_route"
SEED = 42
FIRST = OUT / "first"
ARMS = ("causal_direct",)
LABEL = "history_staged"


@torch.no_grad()
def observed_views(rows, fields, history):
    ordinary = fields["strict_history"]
    stage = {"x": fields["x"], "error": fields["error"], "native": ordinary}
    packed = pack(rows, stage, (history, history), 0.)
    scale = packed.phase.scale
    diff = (history-ordinary).cuda()

    def low(x):
        return (F.avg_pool3d(x.cuda(), (1,4,4))/scale).asinh()

    recent = low(fields["x"][:, :, -4:]).flatten(1,2)
    h = low(history[:, :, :4]).flatten(1,2)
    prev = low(ordinary[:, :, :4]).flatten(1,2)
    delta = low(diff)
    support = packed.phase.support[MOTION].flatten(1,2)
    first_input = torch.cat((recent,h,h,delta[:, :, :4].flatten(1,2),support),1)
    packed = replace(packed, difference=delta)
    assert h.shape==prev.shape and first_input.shape[1]==40
    return packed, diff, packed.anchor, first_input, scale[:, :, 0]


@torch.no_grad()
def build(views, estimate, coefficients):
    p, diff, history, _, _ = views
    early = estimate.cuda()[:, :, None]
    c = torch.as_tensor(coefficients, dtype=history.dtype, device=history.device)
    if c.ndim==1:
        c = c.expand(len(history),-1)
    trajectory = history+early*c[:,None,:,None,None]
    first_features = (F.avg_pool3d(early,(1,4,4))/p.phase.scale).asinh().expand(-1,-1,20,-1,-1)
    f = replace(p.phase, shared=torch.cat((p.phase.shared,first_features),1))
    return ContinuousPacket(replace(p,phase=f),trajectory,None,None,diff)


def risks(rows, source):
    return torch.as_tensor(rows.domain.map(source).to_numpy(), dtype=torch.float32).cuda()


def first_state(rows, fields, views, spec):
    trusted(FOLDED, "folds.csv.gz")
    roster = pd.read_csv(FOLDED/"folds.csv.gz")
    assert roster.input_sha256.tolist()==rows.input_sha256.tolist()
    assert roster.target_sha256.tolist()==rows.target_sha256.tolist()
    fold = roster.fold.to_numpy()
    s = SCHEDULE/str(SEED)
    trusted(s,"draws.csv.gz")
    draw = pd.read_csv(s/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    _, _, history, x, scale = views
    e = (fields["y"].cuda()-history)
    first = torch.empty_like(fields["x"][:, :, 0])
    receipt = {}
    for j in range(3):
        root = FIRST/str(j)
        root.mkdir(exist_ok=True,parents=True)
        chosen = np.flatnonzero(fold==j)
        d = fold_draws(rows,draw,fold,j)
        assert not (fold[d]==j).any()
        native = NATIVE_FIRST_FOLDS/str(j)/"definition.json"
        train_scale = json.loads(native.read_text())["loss_scale"]
        definition = root/"definition.json"
        pd.DataFrame(dict(step=np.repeat(np.arange(1,len(d)+1),8),case=d.flatten())).to_csv(
            root/"draws.csv.gz",index=False,compression=GZIP)
        write(definition,dict(parent=spec,fold=j,weights=train_scale,
                              draws=digest(root/"draws.csv.gz"),source_scale=digest(native)))
        tune = root/"motion"
        optimize(tune,x,scale,e[:,:,0],risks(rows,train_scale),d,SEED,"history_first",digest(definition))
        model = model_from(tune,x.shape[1])
        first[chosen] = score(model,x[chosen],scale[chosen])
        receipt[j] = digest(tune/"receipt.json")
        print("fitted OOF first history",j,len(chosen),flush=True)

    # The full-source, history-only first model was already fitted under this
    # architecture and first-error loss in the matching initial-state study.
    from audit_first_native import OUT as FIRST_NATIVE_TEST

    first_root = FIRST_NATIVE_TEST/str(SEED)/"history_only"
    first_known = model_from(first_root,x.shape[1])
    source_profile = moments(rows,e.cpu(),first,fold)
    c = np.empty((len(rows),20),dtype=np.float32)
    for j in range(3):
        c[fold==j] = profile(source_profile[source_profile.fold.ne(j)]).to_numpy()
    full = profile(source_profile).to_numpy()
    source_profile.to_csv(FIRST/"moments.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(dict(lead=range(1,21),coefficient=full)).to_csv(FIRST/"scalar_profile.csv",index=False)
    save(FIRST,folds=receipt,issued=digest(first_root/"receipt.json"),source_original_exclusions=True,
         updates=3*len(draw),new_native_denoises=0,new_confirmation_opened=0)
    return build(views,first,c),first_known,full


def assemble_history():
    (rows,fields,ends),held,_,scale,identity = assemble()
    views = observed_views(rows,fields,ends[0])
    spec = OUT/"definition.json"
    write(spec,dict(data=identity,code=digest(Path(__file__)),protocol=digest(HERE/"HISTORY_PROTOCOL.md"),
                    source_windows=len(rows),matched_scale=scale,first_seed=SEED,no_native_input=True,
                    prior_first_protocol=digest(NATIVE_FIRST/"receipt.json")))
    p, first_model, c = first_state(rows,fields,views,digest(spec))
    known = []
    for r,b,z in held:
        v = observed_views(r,b,z[0])
        early = score(first_model,v[-2],v[-1])
        q = build(v,early,c)
        known.append((r,b,q))
    y = fields["y"].cuda()
    return rows,p,y,risks(rows,scale),known,digest(spec)


def run(seed,p,y,weight,known,stamp):
    root = OUT/str(seed)
    root.mkdir(exist_ok=True)
    prior = SCHEDULE/str(seed)
    trusted(prior,"draws.csv.gz")
    draw = pd.read_csv(prior/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    salt = root/"definition.json"
    write(salt,dict(parent=stamp,first=digest(FIRST/"receipt.json"),
                    draw=digest(prior/"draws.csv.gz"),seed=seed,arm=LABEL))
    arm = ARMS[0]
    folder = root/arm
    fit(folder,p,y,weight,draw,arm,seed,digest(salt))
    raw = []
    for ck in STAGES:
        trusted(folder,f"step{ck}.pt")
        net = CausalHead(p.features.phase.shared.shape[1]).cuda().eval()
        net.load_state_dict(torch.load(folder/f"step{ck}.pt",weights_only=True,map_location="cpu"))
        with torch.inference_mode():
            for r,b,q in known:
                ids = torch.arange(len(r),device=q.anchor.device)
                actual = torch.cat([net(q,i,arm)[0].cpu() for i in ids.split(12)])
                base = q.anchor.cpu()
                assert torch.equal(actual[:,:,0],base[:,:,0])
                for tag, point in ((LABEL,actual),("history_staged_scalar",base)):
                    output_rows(raw,r,tag,ck,seed,point,b["y"],base)
    pd.DataFrame(raw).to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(salt),fit=digest(folder/"receipt.json"),updates=len(draw),
         uses_native=False,new_native_denoises=0,new_confirmation_opened=0)
    print("fitted pure history continuation",seed,len(draw),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=list(SEEDS))
    args=parser.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    _,p,y,w,known,stamp=assemble_history()
    for seed in args.seeds:
        run(seed,p,y,w,known,stamp)
