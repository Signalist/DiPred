"""Audit the direction and scale of frozen corrections at matching physical times."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from conditioned_model import describe, prepare
from data_band import MatchedWindows
from fine_query import design
from fit_actual_predictors import input_bundle
from fit_conditioned import ROOT as CONDITIONED
from fit_episode import strategy
from fit_experts import initial, predict, restore
from fit_horizon_state import save_receipt, verify
from fit_joint_risk import HISTORY_FITS, NATIVE_FITS
from fit_pair_state import load
from fit_residual_coordinates import coefficients
from hidden_cache import HiddenArchive, RECORD
from paired_windows import paired_indices
from replay_hidden_poitiers import ARCHIVE, get_observed
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT/"audit"


def norm(a):
    return a.square().mean(dim=(1,3,4),keepdim=True).sqrt()


def resized(a, target):
    return a * (norm(target)/norm(a).clamp_min(1e-7))


def decompose(error, action, valid=None):
    if valid is None:
        mask = torch.ones_like(error[:,:1],dtype=torch.bool)
    else:
        mask = valid[:,None]
    e = torch.where(mask,error,0).double()
    a = torch.where(mask,action,0).double()
    size = (2*mask.sum(dim=(1,3,4))).clamp_min(1)
    reference = e.square().sum(dim=(1,3,4))/size
    cross = (e*a).sum(dim=(1,3,4))/size
    energy = a.square().sum(dim=(1,3,4))/size
    final = (e-a).square().sum(dim=(1,3,4))/size
    torch.testing.assert_close(reference - 2*cross + energy,final,atol=1e-12,rtol=1e-10)
    cos = cross/(reference*energy).clamp_min(1e-24).sqrt()
    return torch.stack((reference,cross,energy,final,cos),dim=-1).cpu().numpy()


TERMS = ["frozen_mse","cross","energy","mse","cosine"]


def frame_rows(meta, array, cutoff, **labels):
    n,t,_ = array.shape
    fields = pd.DataFrame(array.reshape(-1,len(TERMS)),columns=TERMS)
    repeated = meta.iloc[meta.index.repeat(t)].reset_index(drop=True)
    repeated["lead"] = list(range(1,t+1))*n
    repeated["seconds"] = repeated.lead * cutoff
    return pd.concat((repeated,fields),axis=1).assign(**labels)


def pair_actions(panel, past, v, action, fold):
    meta = panel.data["rows"].reset_index(drop=True)
    a,b = paired_indices(meta)
    assert torch.equal(past[a],past[b]), f"{panel.scope}: mismatch in the common observed history"
    expected = panel.data["y"]
    if not torch.equal(expected[a,:,1::2],expected[b,:,:10]):
        raise AssertionError(f"{panel.scope}: mismatch at the common physical times")
    left = v[a,:,1::2], action[a,:,1::2]
    right = v[b,:,:10], action[b,:,:10]
    shared = expected[a,:,1::2]
    key = meta.iloc[a][["file","group","boundary"]].reset_index(drop=True)
    data = []
    for side, own, other, indexed in (
        ("fast",left,right,action[b,:,1::2]),
        ("slow",right,left,action[a,:,:10]),
    ):
        center, signal = own
        err = shared-center
        _, partner = other
        actions = dict(
            own=signal, partner=partner, partner_direction=resized(partner,signal),
            partner_energy=resized(signal,partner), same_index_direction=resized(indexed,signal),
            reverse_direction=resized(partner.flip((2,)),signal),
        )
        for name,d in actions.items():
            data.append(frame_rows(key,decompose(err,d),.04,fold=fold,scope=panel.scope,clock=side,arm=name))
    overlap = (left[1]*right[1]).mean((1,3,4))/(norm(left[1])*norm(right[1])).flatten(1).clamp_min(1e-16)
    aligned = pd.DataFrame(overlap.cpu().numpy(),columns=[f"lead_{k}" for k in range(1,11)])
    return data, pd.concat((key,aligned),axis=1).assign(scope=panel.scope,fold=fold)


def oracle(error, action, valid):
    mask = valid[:,None]
    a = torch.where(mask,action,0).double()
    e = torch.where(mask,error,0).double()
    axes = (1,2,3,4)
    alpha = (a*e).sum(axes)/a.square().sum(axes).clamp_min(1e-18)
    return alpha.to(action.dtype)


def external():
    past,tag,identity = get_observed()
    known = CONDITIONED/"facility"/"routing"
    published = verify(known)
    assert sha_file(known/"issue.json") == published["products"]["issue.json"]
    driver = read_json(known/"issue.json")
    tensor = CACHE/driver["cache"]
    assert sha_file(tensor)==driver["tensor"] and driver["source"]==identity and driver["future_labels_read"]==0
    frozen = torch.load(tensor,map_location="cpu",weights_only=True)
    target = ARCHIVE/"target.json"
    limit = read_json(target)
    labels = CACHE/f"{tag}-labels.pt"
    assert sha_file(labels)==limit["labels"] and limit["issue"]==identity
    y = torch.load(labels,map_location="cpu",weights_only=True)
    error = y["y"] - frozen["anchor"]
    key = pd.DataFrame(past["rows"])[["file","group","origin"]].reset_index(drop=True)
    variants = {"issued":frozen["issued"]-frozen["anchor"],
                "measured_branch":frozen["measured_delta"],"numerical_branch":frozen["numerical_delta"]}
    rows, weights = [], []
    bounds = [("all",slice(None)),("within_source_time",slice(0,8)),("after_source_time",slice(8,None))]
    for part,sel in bounds:
        err,valid = error[:,:,sel],y["mask"][:,sel]
        for name,value in variants.items():
            d = value[:,:,sel]
            alpha = oracle(err,d,valid)
            if name=="issued":
                weights.append(key.assign(region=part,unbounded_oracle=alpha.tolist()))
            actions = {"issued":d,"positive_oracle":d*alpha.clamp(0,2).view(-1,1,1,1,1),
                       "signed_oracle":d*alpha.clamp(-2,2).view(-1,1,1,1,1)}
            for arm,signal in actions.items():
                tab = frame_rows(key,decompose(err,signal,valid),.10,region=part,source_action=name,arm=arm)
                if part=="after_source_time":
                    tab["lead"] += 8
                    tab["seconds"] = tab.lead*.10
                rows.append(tab)
    return pd.concat(rows,ignore_index=True), pd.concat(weights,ignore_index=True)


def summarize(frame, by):
    metrics = ["frozen_mse","cross","energy","mse","cosine"]
    tab = frame.groupby([*by,"file"])[metrics].mean().groupby(level=list(range(len(by)))).mean()
    return tab.assign(gain_pct=100*(1-tab.mse/tab.frozen_mse),
                      twice_alignment_pct=200*tab.cross/tab.frozen_mse,
                      energy_pct=100*tab.energy/tab.frozen_mse)


@torch.inference_mode()
def run():
    bank,archive = MatchedWindows(),HiddenArchive()
    OUTPUT.mkdir(exist_ok=True)
    coefficients_path = CONDITIONED/"fits"/"42"
    receipt = verify(coefficients_path)
    expert_path = CONDITIONED/"expert_fits"/"42"
    expert_proof = verify(expert_path)
    rows,cosines = [],[]
    for fold in range(len(FOLDS)):
        _,_,panels,_,_,cutoff,*_ = bank.fold(fold)
        base,proxy = strategy("measured",fold,42,cutoff)
        models = [load(p/str(fold)/"pair_mse",960) for p in (NATIVE_FITS,HISTORY_FITS)]
        scalars = coefficients(fold)
        stats_file = coefficients_path/f"stats_{fold}.json"
        assert sha_file(stats_file)==receipt["products"][stats_file.name]
        norm_stats = read_json(stats_file)
        root = expert_path/str(fold)/"expert_aligned"
        assert expert_proof["fits"][f"{fold}/expert_aligned"] == sha_file(root/"receipt.json")
        model = restore(root,480,initial(fold))
        for panel in panels:
            legal = input_bundle(panel,slice(None),archive,base,proxy,models,scalars)
            standard = tuple(legal.past.new_tensor(norm_stats[key]) for key in ("center","scale"))
            packed = prepare(design(legal)["fine_actual"],describe(legal.past,legal.sound,legal.movement),standard)
            forecast,delta,_ = predict(model,packed,"expert_aligned")
            torch.testing.assert_close(forecast,legal.centers[:,0]+delta,atol=1e-7,rtol=1e-6)
            details,cos = pair_actions(panel,legal.past,legal.centers[:,0],delta,fold)
            rows.extend(details)
            cosines.append(cos)
        print(f"Fold {fold} common physical action audit complete",flush=True)
    native = pd.concat(rows,ignore_index=True)
    native.to_csv(OUTPUT/"common_leads.csv.gz",index=False,compression=GZIP)
    summary = summarize(native,["scope","clock","arm"])
    summary.to_csv(OUTPUT/"common_summary.csv")
    pd.concat(cosines).to_csv(OUTPUT/"action_cosines.csv",index=False)
    replay,weights = external()
    replay.to_csv(OUTPUT/"poitiers_leads.csv.gz",index=False,compression=GZIP)
    weights.to_csv(OUTPUT/"poitiers_oracle_scales.csv",index=False)
    ext = summarize(replay,["region","source_action","arm"])
    ext.to_csv(OUTPUT/"poitiers_summary.csv")
    write(OUTPUT/"definition.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"AUDIT.md"),
                                       data=bank.provenance,native=sha_file(RECORD/"receipt.json"),
                                       experts=sha_file(expert_path/"receipt.json")))
    save_receipt(OUTPUT,"receipt.json",definition=sha_file(OUTPUT/"definition.json"),
                 true_future_used_for_diagnostics=True,updates=0,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(summary[["gain_pct","cosine"]].round(5).to_string(),flush=True)
    print(ext[["gain_pct","cosine"]].round(5).to_string(),flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
