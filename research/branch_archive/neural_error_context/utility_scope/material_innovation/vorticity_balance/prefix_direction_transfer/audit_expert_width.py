"""Use the same cross-fit-width experts at serving time to isolate a distribution shift."""

import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from fit_direction_readout import MEDIA, ROOT, sources
from fit_hidden import load, signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_nested_ensemble import OUT, cues, freeze_experts, infer, net_at
from hidden_cache import HiddenArchive
from physical_scores import fit_scores
from prepare_nested_terminal import OUT as NESTED, restore_scales
from prepare_prefix_direction import BANK, read_prefix
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ACTIVE = ("ensemble_signed","ensemble_raw","ensemble_no_hidden")


def experts(fold,seed,half):
    sub = NESTED/str(seed)/str(fold)
    note = read_json(sub/"receipt.json")["models"][str(half)]
    out = []
    for medium in MEDIA:
        p = sub/str(half)/medium
        assert sha_file(p/"receipt.json")==note[medium]
        receipt = read_json(p/"receipt.json")
        assert receipt["state"]==sha_file(p/"state/receipt.json")
        out.append((load(p/"state",960),restore_scales(p)))
    return out


def run(seed):
    torch.backends.cuda.matmul.allow_tf32=False
    published = OUT/f"{seed}_480"
    out = ROOT/f"expert_coverage/{seed}"
    out.mkdir(exist_ok=True,parents=True)
    archive,source = HiddenArchive(), MatchedWindows()
    raw,utility,energy = [],[],[]
    for fold,_ in enumerate(FOLDS):
        _,_,panels,*_ = source.fold(fold)
        prefix = read_prefix(BANK/str(seed)/str(fold)/"observed_prefix")
        half_nets = [experts(fold,seed,j) for j in range(2)]
        once = [sources(seed,fold,medium)[:2] for medium in MEDIA]
        nets = {}
        for arm in ACTIVE:
            path = published/f"{fold}/{arm}"
            assert sha_file(path/"receipt.json")==read_json(published/"receipt.json")["fits"][f"{fold}/{arm}"]
            nets[arm] = net_at(path,480)
        for panel in panels:
            variants = [cues(panel,prefix,freeze_experts(panel,archive,ref)) for ref in [once,*half_nets]]
            assert torch.equal(variants[0].point,variants[-1].point)
            base = variants[0].point.cpu()
            ids = panel.data["rows"][["file","group","rate","boundary"]]
            for size,v in zip(("all","half_0","half_1"),variants):
                seconds = v.vectors.square().mean((2,3,4,5)).cpu()
                energy.extend(dict(scope=panel.scope,fold=fold,subset=size,**row,
                                   measured_immediate=ci[0],measured_state=ci[1],numerical_immediate=ci[2],numerical_state=ci[3])
                              for row,ci in zip(ids.to_dict("records"),seconds.tolist()))
            for arm,net in nets.items():
                all_d, a, b = [infer(net,variant,arm).cpu() for variant in variants]
                for orig,d in (("full",all_d),("nested_0",a),("nested_1",b),("nested_mean",(a+b)*.5)):
                    label = f"{arm}_{orig}"
                    point = base+d
                    assert torch.equal(point[:,:,0],base[:,:,0])
                    records(raw,panel,fold,label,0,seed,point)
                    signed_rows(utility,panel,label,"coverage",fold,seed,0,point,d)
        print("matched serving expert coverage",seed,fold,flush=True)
    data = with_columns(pd.DataFrame(raw))
    keys = ["scope","file","rate","boundary","arm","seed"]
    assert not data.duplicated(keys+["lead"]).any() and data.groupby(keys).lead.nunique().eq(20).all()
    old = checked(published,"physical_leads.csv.gz").query("checkpoint==480 and arm in @ACTIVE")
    m = data[data.arm.str.endswith("_full")].assign(arm=lambda f:f.arm.str.replace(r"_full$","",regex=True))
    paired = old.merge(m,on=keys+["lead"],validate="one_to_one")
    assert len(paired)==len(m)==len(old)
    torch.testing.assert_close(torch.as_tensor(paired.mse_x.to_numpy()),torch.as_tensor(paired.mse_y.to_numpy()),rtol=1e-6,atol=1e-9)
    opponents = ("ensemble_anchor","ensemble_measured_expert","ensemble_numerical_expert","ensemble_source_linear")
    refs = checked(published,"physical_leads.csv.gz").query("arm in @opponents")
    raw = pd.concat((data,refs),ignore_index=True)
    pairs = [(f"{arm}_nested_mean",ref) for arm in ACTIVE for ref in (f"{arm}_full",*opponents)]
    pairs.extend((f"{arm}_nested_0",f"{arm}_nested_1") for arm in ACTIVE)
    fit_scores(raw,pairs,[0]).to_csv(out/"paired.csv",index=False)
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(energy).to_csv(out/"expert_energies.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",code=sha_file(__file__),original_ensemble=sha_file(published/"receipt.json"),
                 nested=sha_file(NESTED/str(seed)/"receipt.json"),candidate_heads_per_sample=4,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = opts.parse_args()
    configure()
    run(args.seed)
