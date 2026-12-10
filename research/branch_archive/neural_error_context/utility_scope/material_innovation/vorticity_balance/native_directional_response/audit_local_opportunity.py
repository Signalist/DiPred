"""Test local direction capacity with fixed rank and explicitly isolated truth."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_predictor_span import project
from hidden_cache import HiddenArchive,tensor_keys
from issue_direction_panel import KEYS,OUT as ISSUED,ROOT,TAG,accepted
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_direction_panel import ANCHOR,OUT as BEFORE
from score_external import GZIP
from train_prefix import configure

sys.path.append(str(ROOT/"history_transport"))
from issue_history_transport import ISSUED as HIST_ISSUED, verify_stage

OUT = ROOT / "local_opportunity"
BLOCK = (5,16,16)
CONTROL = ("stage_change","space_shift","motion_history","full_response","cross_block","signed_history")


def blocks(x):
    n,c,t,h,w = x.shape
    dt,dh,dw = BLOCK
    shaped = x.reshape(n,c,t//dt,dt,h//dh,dh,w//dw,dw)
    return shaped.permute(0,2,4,6,1,3,5,7).reshape(n,-1,c*dt*dh*dw).double()


def physical(x,like):
    n,c,t,h,w = like.shape
    dt,dh,dw = BLOCK
    return x.reshape(n,t//dt,h//dh,w//dw,c,dt,dh,dw).permute(0,4,1,5,2,6,3,7).reshape_as(like).to(like)


def direction(x):
    energy = x.square().sum(-1,keepdim=True)
    return torch.where(energy>1e-18,x/energy.clamp_min(1e-18).sqrt(),0)


def direction_outcomes(p, y, issued):
    residual = blocks(y-p)
    probe = direction(issued["probe"])
    aligned = (residual*probe).sum(-1,keepdim=True)*probe
    results = {}
    stats = {}
    for k,raw in issued.items():
        d = direction(raw)
        alpha = (residual*d).sum(-1,keepdim=True)
        results[k+"_nonnegative"] = p+physical(alpha.clamp_min(0)*d,p)
        results[k+"_signed"] = p+physical(alpha*d,p)
        stats[k] = torch.cat((alpha,raw.norm(dim=-1,keepdim=True),d.square().sum(-1,keepdim=True)),dim=-1)
        if k in CONTROL:
            extra = direction(raw-(raw*probe).sum(-1,keepdim=True)*probe)
            assert (extra*probe).sum(-1).abs().max()<1e-8
            delta = aligned+(residual*extra).sum(-1,keepdim=True)*extra
            results[f"probe_plus_{k}"] = p+physical(delta,p)
    return results,stats


def positions(roster, match, fold):
    join = ["fold",*KEYS]
    body = roster.reset_index().set_index(join)
    assert body.index.is_unique
    index = pd.MultiIndex.from_frame(match.assign(fold=fold)[join])
    return body.loc[index]


@torch.inference_mode()
def run():
    response, rows, _ = accepted()
    history, history_rows, _ = verify_stage()
    fixed = checked(BEFORE,"physical_leads.csv.gz")
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage,basis,experts = map(verify,(COVERAGE,BASIS,EXPERTS))
    values, fact = [],[]
    for fold in range(len(FOLDS)):
        _,_,_,held = batches(bank,archive,fold,coverage,basis,experts)
        panel,item,p = next(q for q in held if q[0].scope==TAG)
        meta = panel.data["rows"]
        left,right = positions(rows,meta,fold), positions(history_rows,meta,fold)
        assert left.past_sha256.to_list() == right.past_sha256.to_list() == tensor_keys(panel.data["x"])
        sources = {k:v[left["index"].to_list()].to(p) for k,v in response.items() if k!="native"}
        sources.update({k:v[right["index"].to_list()].to(p) for k,v in history.items()})
        d = item.base.fine.data
        vectors = {k:blocks(project(v,d.direction,d.native-d.centers[:,1])) for k,v in sources.items()}
        records(values,panel,fold,ANCHOR,0,42,p.cpu())
        predictions, stats = direction_outcomes(p,panel.data["y"],vectors)
        for k,result in predictions.items():
            records(values,panel,fold,k,0,42,result.cpu())
        count = next(iter(stats.values())).shape[1]
        roster = meta[KEYS].reset_index(drop=True).loc[lambda a:a.index.repeat(count)].reset_index(drop=True)
        roster["block"] = np.tile(np.arange(count),len(meta))
        for k,summary in stats.items():
            frame = roster.assign(fold=fold,arm=k)
            frame[["signed_projection","direction_norm","usable"]] = summary.flatten(0,1).cpu().numpy()
            fact.append(frame)
        print(f"Fold {fold}: compared truth-assisted direction spaces on {len(p)} measured windows",flush=True)
    scoped = with_columns(pd.DataFrame(values))
    anchor_parity(scoped,fixed,ANCHOR,ANCHOR)
    distinct = sorted(set(scoped.arm)-{ANCHOR})
    pairs = [(k,ANCHOR) for k in distinct]
    pairs.extend((k,"probe_signed") for k in distinct if k.endswith("_signed") and k!="probe_signed")
    pairs.extend((f"probe_plus_{k}", "probe_plus_"+c) for k in CONTROL[3:] for c in CONTROL[:3])
    compared = fit_scores(scoped,pairs,[0])
    OUT.mkdir(exist_ok=True)
    scoped.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(fact,ignore_index=True).to_csv(OUT/"block_coefficients.csv.gz",index=False,compression=GZIP)
    compared.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),protocol=sha_file(ROOT/"LOCAL_OPPORTUNITY.md"),
                 histories=sha_file(HIST_ISSUED/"receipt.json"),responses=sha_file(ISSUED/"receipt.json"),
                 previous_scores=sha_file(BEFORE/"receipt.json"),anchors=sha_file(EXPERTS/"receipt.json"),
                 block=BLOCK,truth_assisted=True,new_confirmation_opened=0,new_native_denoises=0)
    print(compared.query("rate==0 and view=='full' and metric=='mse'")
          [["arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
