"""Energy-matched tests and target-visible oracle bounds around the pure-history forecast."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired
from fit_anchor_factor import HERE, KEY, OUT, SEEDS, design, issue, registry
from fit_material import set_device
from kinematics_data import digest
from learned_basis import field_from, tiles
from neural_frozen_archive import require

X="history_base_history"
A=("history_base_native","history_base_displaced","issued_base_native")
STAMP=Path(__file__).with_name("DIRECTION_DIAGNOSTIC.md")


def contrasts(e,d):
    q=e-d
    risk=q.square().mean((0,2,3,4,5))
    point=(e*d).mean((0,2,3,4,5))
    power=d.square().mean((0,2,3,4,5))
    assert torch.allclose(risk,e.square().mean((0,2,3,4,5))+power-2*point,rtol=2e-5,atol=2e-9)
    return torch.stack((risk,point,power),dim=-1).cpu().numpy()


def scaled_direct(d,e):
    axes=(0,2,3,4,5)
    dot=(e*d).sum(axes)
    power=d.square().sum(axes).clamp_min(1e-12)
    di=(dot/power).clamp(0,1)
    return d*di[None,:,None,None,None,None]


def layout(d):
    return tiles(d.flatten(0,1)).unflatten(0,tuple(d.shape[:2]))


def block_blend(d,e):
    ds=layout(d)
    es=layout(e)
    axes=(0,4,5,6,7)
    coeff=((ds*es).sum(axes)/ds.square().sum(axes).clamp_min(1e-12)).clamp(0,1)
    projected=ds*coeff[None,:,:,:,None,None,None,None]
    return field_from(projected.flatten(0,1)).unflatten(0,tuple(d.shape[:2]))


def matching(deltas):
    packed={k:layout(v) for k,v in deltas.items()}
    norm={k:v.square().sum((4,6,7),keepdim=True).sqrt() for k,v in packed.items()}
    common=torch.stack(tuple(norm.values())).mean(0)*torch.stack([z.gt(1e-12) for z in norm.values()]).all(0)
    return {k:field_from((v*common/norm[k].clamp_min(1e-12)).flatten(0,1)).unflatten(
        0,tuple(deltas[k].shape[:2])) for k,v in packed.items()}


@torch.inference_mode()
def main():
    set_device()
    base=json.loads((OUT/"receipt.json").read_text())
    bank,index,previous,target,tag=registry()
    f=issue(bank,design(bank),base["training"],base["source_issued_head_weights"],previous)
    p={k:torch.stack([f[f"{k}__{s}"] for s in SEEDS]) for k in (X,*A)}
    y=torch.load(require(target,tag),map_location="cpu",weights_only=False)
    for col in KEY:
        assert index[col].tolist()==[d[col] for d in y["rows"]]
    truth=y["y"].cuda()
    assert torch.equal(truth[::2,:,1::2],truth[1::2,:,:10])
    center=p[X]
    e=truth[None]-center
    delta={k:p[k]-center for k in A}
    shares=matching({k:delta[k] for k in A[:2]})
    parts=[]
    tags=index[list(KEY)].reset_index(drop=True)
    def score(statement,d):
        parts.append(pd.concat((tags,pd.DataFrame(contrasts(e,d),columns=["mse","dot","energy"])),axis=1).assign(arm=statement))
    score(X,torch.zeros_like(e))
    for k,d in delta.items():
        score(k,d)
        score(k+"_offline_window_blend",scaled_direct(d,e))
        score(k+"_offline_local_blend",block_blend(d,e))
        if k in shares:
            score(k+"_equal_energy",shares[k])
    all_scores=pd.concat(parts,ignore_index=True)
    variance=all_scores[all_scores.arm.str.endswith("_equal_energy")].pivot(index=list(KEY),columns="arm",values="energy").to_numpy()
    eq=np.ptp(variance,axis=-1)/np.maximum(variance.max(axis=-1),1e-12)
    assert eq.max()<1e-6
    all_scores.to_csv(OUT/"directed_utility_windows.csv",index=False)
    summaries=[]
    for rate,g in all_scores.groupby("rate"):
        for k in sorted(set(g.arm)-{X}):
            for ref in (X,"history_base_displaced_equal_energy") if k=="history_base_native_equal_energy" else (X,):
                s=paired(g[g.arm.isin((k,ref))],"mse","arm",k,ref)
                summaries.append(dict(rate=rate,arm=k,reference=ref,**s))
    pd.DataFrame(summaries).to_csv(OUT/"directed_utility_paired.csv",index=False)
    hard=[]
    base_raw=pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False)
    raw=base_raw[base_raw.arm.isin((X,*A))]
    scopes=("panel","rate","file","boundary","origin","arm","seed")
    whole=raw.groupby(list(scopes)).mse.mean().groupby(level=list(scopes[:-1])).mean().unstack()
    for (panel,rate),g in whole.groupby(level=["panel","rate"]):
        for arm in A:
            f=g.assign(hard=np.minimum(g[X],g[arm])).groupby(level="file").mean()
            relief=1-f.hard.mean()/min(f[X].mean(),f[arm].mean())
            hard.append(dict(panel=panel,rate=rate,companion=arm,windows=len(g),
                             ceiling_beyond_best_endpoint=100*relief))
    pd.DataFrame(hard).to_csv(OUT/"oracle_hard_switch.csv",index=False)
    state=dict(src=digest(OUT/"receipt.json"),code=digest(Path(__file__)),protocol=digest(STAMP),
               window_score_rows=len(all_scores),max_matched_energy_relative_discrepancy=float(eq.max()),
               target_visible_outputs_used_only_for_oracles=True,new_native_calls=0,confirmation_opened=0)
    (OUT/"directed_utility_receipt.json").write_text(json.dumps(state,indent=2)+"\n")
    print("Scored",len(all_scores),"actual directional utility records with an unchanged pure-history anchor.")


if __name__=="__main__":
    main()
