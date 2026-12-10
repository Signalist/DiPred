"""Locate the gap between one-step increment fit and cumulative point utility."""

from link_bridge import ARMS, OUT as BRIDGE, integrated, load_net, pack_actions

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from fit_driven import BASE
from fit_horizon_state import save_receipt
from fit_pair_relations import OUT as PAIRS, Reader, prepare, tables
from fit_prefix_adaptation import OUT as DIRECT, PrefixCorrection
from joint_data import ROOT, Windows
from physical_fields import KEYS
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"integration_audit"


def moments(error,action):
    dims = (1,2,3,4)
    full_power = action.square().mean(dims)
    full_match = (2*error*action).mean(dims)
    center_error = error.mean(2,keepdim=True)
    center_action = action.mean(2,keepdim=True)
    mean_match = (2*center_error*center_action).mean(dims)
    mean_power = center_action.square().mean(dims)
    diff_action = torch.cat((action[:,:,:1],action.diff(dim=2)),dim=2)
    multiplicity = (20-torch.arange(20,device=action.device)).to(action)
    diagonal = (diff_action.square().mean((1,3,4))*multiplicity).mean(1)
    reverse_prefix = error.flip(2).cumsum(2).flip(2)
    integrated_match = (2*reverse_prefix*diff_action).mean(dims)
    torch.testing.assert_close(full_match,integrated_match,rtol=3e-10,atol=1e-13)
    return dict(base=error.square().mean(dims),alignment=full_match,power=full_power,
                alignment_mean=mean_match,power_mean=mean_power,
                alignment_dynamic=full_match-mean_match,power_dynamic=full_power-mean_power,
                diagonal_increment_power=diagonal,off_diagonal_increment_power=full_power-diagonal)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    pixels = checked(BRIDGE,"physical_leads.csv.gz")
    recorded = checked(BRIDGE,"point_paired.csv")
    scales = checked(BRIDGE,"source_scales.csv").set_index(["fold","arm","medium","rate"])
    bank = Windows()
    summary = []
    for fold in range(len(FOLDS)):
        source,held,_ = bank.fold(fold)
        p = prepare(source)
        relation = load_net(PAIRS,fold,"aligned",Reader(p.shared.shape[-1]+p.edge["aligned"].shape[-1]))
        direct = load_net(DIRECT/"42",fold,"issued_context",PrefixCorrection())
        table,rms = tables(p)
        for item in held:
            case = prepare(item)
            later,_,remainder,actions,_ = pack_actions(item,item.panel.data["x"],relation,direct,table,rms,case)
            keys = item.rows[KEYS].reset_index(drop=True).assign(scope=item.panel.scope,medium=item.rows.medium.to_numpy())
            for arm,v in actions.items():
                scale = remainder.new_tensor([scales.loc[fold,arm,m,r].point for m,r in zip(item.rows.medium,item.rows.rate)])
                action = integrated(v,later,remainder)*scale[:,None,None,None,None]
                pieces = moments(remainder.double(),action.double())
                summary.append(keys.assign(arm=arm,**{k:t.cpu().numpy() for k,t in pieces.items()}))
        print(f"Fold {fold}: verified point utility and cross-time energy decomposition.",flush=True)
    raw = pd.concat(summary,ignore_index=True)
    raw.to_csv(OUT/"by_window.csv.gz",index=False,compression=GZIP)
    table = raw.groupby(["scope","arm","rate","file"]).mean(numeric_only=True).groupby(level=[0,1,2]).mean()
    cols = list(next(iter(summary)).columns)[len(KEYS)+3:]
    terms = table[cols].div(table.base,axis=0)*100
    terms["gain_pct"] = terms.alignment-terms.power
    result = terms.groupby(level=["scope","arm"]).mean()
    for a in ARMS:
        expected = recorded.query('arm==@a and view=="full" and metric=="mse" and rate==0').set_index("scope").effect_pct
        np.testing.assert_allclose(result.xs(a,level="arm").gain_pct,expected,
                                   atol=2e-5,rtol=0)
    result.to_csv(OUT/"decomposition.csv")
    pairs = [(a,b) for a,b in (("offline_true","offline_true_table"),
                              ("legal_direct","legal_direct_table"),("offline_true","legal_direct"),
                              ("offline_true_table","legal_direct_table"))]
    score = fit_scores(pixels,pairs,(1,))
    score.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",code=sha_file(__file__),bridge=sha_file(BRIDGE/"receipt.json"),
                 offline_diagnostics=True,new_native_denoises=0,new_confirmation_opened=0)
    print(result.round(5).to_string())
    print(score.query('view=="full" and metric=="mse" and rate==0')[[
        "scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
