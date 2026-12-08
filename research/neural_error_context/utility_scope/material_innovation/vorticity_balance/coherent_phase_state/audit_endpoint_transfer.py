"""Measure the transfer of local signed phase from legal earlier and recent backtests."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from audit_direction import time_derivative
from audit_phase_coherence import coefficient, moments, pool, tangents, update
from data_band import MatchedWindows
from episode_model import coarse
from fit_broad_coverage import ANCHOR_LABEL
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from hidden_cache import HiddenArchive
from intersection import patches
from observed_pairs import SUPPORT
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"endpoint_transfer"
CALIBRATION = ROOT.parent/"broad_mixture_measured_coverage"/"phase_coherence"


def observed_coefficients(past, cadence, forecaster, start, lag):
    targets = torch.arange(start,start+4,device=past.device)
    ids = targets[:,None]-lag-torch.arange(SUPPORT-1,-1,-1,device=past.device)[None]
    assert ids.min() >= 0 and (ids < targets[:,None]).all() and targets.max() <= 19
    n,c,_,h,w = past.shape
    x = past[:,:,ids].permute(0,2,1,3,4,5).reshape(n*4,c,SUPPORT,h,w)
    d = cadence.repeat_interleave(4)
    lead = torch.full((n*4,),lag,device=past.device,dtype=torch.long)
    estimate,_ = forecaster(x,d,lead)
    estimate = estimate.reshape(n,4,c,h,w).transpose(1,2)
    tangent = time_derivative(estimate).double()
    residual = (past[:,:,targets]-estimate).double()
    joint = (residual*tangent).sum(1)
    power = tangent.square().sum(1)
    gathered = F.avg_pool3d(torch.stack((joint,power),dim=1),(4,h//2,w//4),divisor_override=1)
    return coefficient(gathered).squeeze(1),gathered[:,1,0]


def quantities(a,b,weight):
    inner = (weight*a*b).sum((1,2))
    aa = (weight*a.square()).sum((1,2))
    bb = (weight*b.square()).sum((1,2))
    match = (weight*(a.sign()==b.sign())).sum((1,2))
    return torch.stack((inner,aa,bb,match,weight.sum((1,2))),dim=1).cpu().numpy()


@torch.inference_mode()
def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    raw,stats = [],[]
    fields = ["dot","predicted_energy","target_energy","same_sign","weights"]
    for fold in range(len(FOLDS)):
        _,_,_,panels = batches(bank,archive,fold,coverage,basis,experts)
        forward = auxiliary(fold,aux)["forward"]
        for panel,inputs,p in panels:
            if panel.scope != "measured_original":
                continue
            data = inputs.base.fine.data
            x = coarse(panel.data["x"])
            direction,_ = tangents(p,data)
            factors,block = pool(moments(patches(panel.data["y"]-p).double(),direction,*p.shape[-2:]),5,16)
            desired = coefficient(factors)
            first_weights = factors[:,1,0]
            roster = panel.data["rows"][["file","group","rate","boundary"]]
            records(raw,panel,fold,ANCHOR_LABEL,0,42,p.cpu())
            for lag in (1,4):
                early,early_weight = observed_coefficients(x,data.rates,forward,8,lag)
                recent,recent_weight = observed_coefficients(x,data.rates,forward,16,lag)
                options = (("early",early),("recent",recent),("recent_shift",recent.roll(1,dims=-1)))
                for name,a in options:
                    tag = f"{name}_lag{lag}"
                    trial = torch.zeros_like(desired)
                    trial[:,0] = a
                    output = update(p,direction,trial,block)
                    assert torch.equal(output[:,:,5:],p[:,:,5:])
                    records(raw,panel,fold,tag,0,42,output.cpu())
                    for target,value,e in (("forecast_first5",desired[:,0],first_weights),
                                           ("observed_recent",recent,recent_weight)):
                        if name=="recent" and target=="observed_recent":
                            continue
                        scores = roster.assign(fold=fold,arm=tag,target=target)
                        scores[fields] = quantities(a,value,e)
                        stats.append(scores)
            print(f"Fold {fold} endpoint transfer scored on observed real windows",flush=True)
    table = with_columns(pd.DataFrame(raw))
    reference = checked(CALIBRATION,"physical_leads.csv.gz")
    anchor_parity(table,reference,ANCHOR_LABEL,ANCHOR_LABEL)
    choices = sorted(set(table.arm)-{ANCHOR_LABEL})
    combos = [(k,ANCHOR_LABEL) for k in choices]
    combos.extend((f"recent_lag{l}", f"{a}_lag{l}") for l in (1,4) for a in ("early","recent_shift"))
    metric = fit_scores(table,combos,[0])
    values = pd.concat(stats,ignore_index=True)
    pooled = values.groupby(["arm","target","rate","file"])[fields].sum()
    energy = (pooled.predicted_energy*pooled.target_energy).pow(.5).replace(0,np.nan)
    pooled["cosine"] = pooled["dot"]/energy
    pooled["agreement"] = pooled.same_sign/pooled.weights.replace(0,np.nan)
    summary = pooled.groupby(level=["arm","target","rate"])[["cosine","agreement"]].mean().reset_index()
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    values.to_csv(OUT/"signed_by_window.csv",index=False)
    summary.to_csv(OUT/"alignment.csv",index=False)
    metric.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json", code=sha_file(Path(__file__)),protocol=sha_file(ROOT/"ENDPOINT_AUDIT.md"),
                 data=bank.provenance,auxiliary=sha_file(AUX/"receipt.json"),
                 anchor_check=sha_file(CALIBRATION/"receipt.json"),new_native_denoises=0,
                 new_confirmation_opened=0,model_selected=False)
    print(summary.round(4).to_string(index=False),flush=True)
    print(metric.query("rate==0 and view=='full' and metric in ['mse','early5']")
          [["arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
