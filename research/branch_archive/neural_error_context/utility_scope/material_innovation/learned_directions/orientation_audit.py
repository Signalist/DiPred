"""Separate amplitude, sign and in-span direction using frozen physical predictions."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired, render
from episode_data import Support
from fit_material import set_device
from frozen_inputs import load_activity
from kinematics_data import digest
from learned_basis import ANCHOR, BLOCKS, HERE, HISTORY, OUT, TILE_H, TILE_W, constrain, inputs, projection, tiles
from projected_phase import short_issues
from train_directions import OBSERVATION_KEY, geometry, norm_loss, output, restore

MODES = ("native_basis", "history_basis", "displaced_basis", "native_point")


def axis_projection(axis, residual, radius, positive=False):
    unit = F.normalize(axis,dim=-1,eps=1e-12)
    coeff = (unit*residual).sum(-1,keepdim=True)
    coeff = torch.minimum(coeff,radius)
    coeff = coeff.clamp_min(0) if positive else torch.maximum(coeff,-radius)
    return unit*coeff


def legal_reference(bank, ids, mode):
    base = bank[HISTORY][ids]
    q = bank["empirical"][ids] if mode == "history_basis" else bank["native"][ids]
    field = q-base
    return field.roll((TILE_H,TILE_W),(-2,-1)) if mode == "displaced_basis" else field


def load(split):
    bank,index,identity = load_activity(split)
    bank["support"] = short_issues(bank["x"],Support())
    index["panel"] = "activity"
    return bank,index,identity


def lesson(fit,index,models):
    train = index.query('domain == "source"')
    collected = []
    for start in range(0,len(train),12):
        ids = train.index.to_numpy()[start:start+12]
        base,target = (fit[k][ids] for k in (ANCHOR,"y"))
        e = target-base
        for mode,net in models.items():
            d = output(net,inputs(fit,ids,mode),mode)[0]
            values = torch.stack([torch.stack(((g*r).flatten(1).sum(1),g.square().flatten(1).sum(1)))
                                  for g,r in zip(d.split(BLOCKS,2),e.split(BLOCKS,2))]).cpu().numpy()
            for block,(dot,energy) in enumerate(values,1):
                collected.append(pd.DataFrame(dict(file=index.file.iloc[ids].tolist(), mode=mode,block=block,
                                                   dot=dot,energy=energy)))
    source = pd.concat(collected,ignore_index=True)
    file_balanced = source.groupby(["mode","block","file"])[["dot","energy"]].mean()
    blocks = file_balanced.groupby(level=["mode","block"]).mean()
    global_ = blocks.groupby(level="mode").sum()
    scales = {
        "global": (global_["dot"]/global_.energy.clip(lower=1e-12)).clip(lower=0,upper=1),
        "segment": (blocks["dot"]/blocks.energy.clip(lower=1e-12)).clip(lower=0,upper=1)
    }
    return source,scales


def investigate(bank,index,models,scales):
    out = []
    for start in range(0,len(index),12):
        ids = np.arange(start,min(start+12,len(index)))
        e = bank["y"][ids]-bank[ANCHOR][ids]
        cells = e[0].numel()
        fitted = {k:output(net,inputs(bank,ids,k),k) for k,net in models.items()}
        norms = [torch.stack([fitted[k][2][j].norm(dim=-1,keepdim=True) for k in MODES[:3]]).mean(0)
                 for j in range(len(BLOCKS))]
        for mode,(_,basis,action,_) in fitted.items():
            target,_ = geometry(e,basis)
            a_ref = [tiles(c).flatten(3) for c in legal_reference(bank,ids,mode).split(BLOCKS,2)]
            s_ref = [projection(q,r) for q,r in zip(basis,a_ref)]
            actions = {"actual":action,
                       "train_scale_global":[scales["global"][mode]*u for u in action],
                       "train_scale_segment":[scales["segment"][mode,j+1]*u for j,u in enumerate(action)]}
            for bound,radius in (("equal",norms),("own",[u.norm(dim=-1,keepdim=True) for u in action])):
                for name,axis in (("issued",action),("reference",s_ref)):
                    for label,positive in (("positive",True),("signed",False)):
                        actions[f"{bound}_{name}_{label}"] = [axis_projection(a,r,l,positive)
                                                               for a,r,l in zip(axis,target,radius)]
                fitted_truth = [constrain(projection(q,r),l) for q,r,l in zip(basis,target,radius)]
                actions[f"{bound}_plane"] = fitted_truth
            actions["simple_refit"] = [torch.zeros_like(u) for u in action]
            keys = list(OBSERVATION_KEY)
            meta = index.iloc[ids][keys].reset_index(drop=True)
            for metric,choice in actions.items():
                loss = norm_loss([u-r for u,r in zip(choice,target)],cells).cpu().numpy()
                energy = norm_loss(choice,cells).cpu().numpy()
                out.append(meta.assign(mode=mode,view=metric,mse=loss,energy=energy))
    return pd.concat(out,ignore_index=True)


@torch.inference_mode()
def main():
    set_device()
    root = OUT/"42"
    end = 720
    info = json.loads((root/"receipt.json").read_text())
    bank,index,training = load("fit")
    held,held_index,development = load("development")
    assert set(zip(index.domain,index.file)).isdisjoint(zip(held_index.domain,held_index.file))
    models = {k:restore(root,k,end,info["training"][k]["weights"][str(end)]) for k in MODES}
    source,scales = lesson(bank,index,models)
    out = root/"orientation"
    out.mkdir(exist_ok=True)
    source.to_csv(out/"fit_amplitudes.csv.gz",index=False)
    for name,data in scales.items():
        data.rename("coefficient").to_csv(out/f"coefficients_{name}.csv")
    scores = investigate(held,held_index,models,scales)
    assert len(scores)==42*len(MODES)*14
    scores.to_csv(out/"physical_windows.csv.gz",index=False)
    file = scores.groupby(["domain","stratum","role","rate","file","mode","view"])[["mse","energy"]].mean().reset_index()
    saved = []
    for (domain,stratum,mode),part in file.groupby(["domain","stratum","mode"]):
        m = part.pivot_table(index=["role","file","rate"],columns="view",values="mse")
        assert (m.equal_issued_positive <= m.simple_refit+2e-9).all()
        for suffix in ("equal","own"):
            assert (m[f"{suffix}_issued_signed"] <= m[f"{suffix}_issued_positive"]+2e-9).all()
            assert (m[f"{suffix}_plane"] <= m[f"{suffix}_issued_signed"]+2e-9).all()
            assert (m[f"{suffix}_plane"] <= m[f"{suffix}_reference_signed"]+2e-9).all()
        for name in sorted(set(part.view)-{"simple_refit"}):
            stats = paired(part[part.view.isin((name,"simple_refit"))],"mse","view",name,"simple_refit")
            saved.append(dict(domain=domain,stratum=stratum,arm=mode,view=name,**stats))
    pd.DataFrame(saved).to_csv(out/"paired.csv",index=False)
    c = pd.read_csv(root/"curves.csv")
    fig = c[c.domain.eq("numerical_controlled_cylinder")].pivot(index="lead",columns="arm",values="mse")
    labels = {"native":"Native DiPred","simple_refit":"Frozen SimpleRes","prior_final":"Strong point",
              "native_basis":"Native local basis","history_basis":"History local basis",
              "displaced_basis":"Displaced basis","direct_field":"Native direct field"}
    render(fig,labels,root/"canonical_numerical_controlled_cylinder_canonical")
    receipt = dict(code=digest(Path(__file__)),model_record=digest(root/"receipt.json"),source=training,
                   held=development, checkpoint=end,fit_files=source.file.nunique(), windows=len(held_index),
                   physical_scores=len(scores),shared_equal_radius_for_native_history_displaced=True,
                   new_denoises=0,confirmation_opened=0)
    (out/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print("Verified amplitude, sign and plane optima on",len(scores),"actual window scores.",flush=True)


if __name__ == "__main__":
    main()
