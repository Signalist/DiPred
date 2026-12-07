"""Compare features centered on the actual add-back forecast with the pilot."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import ROOT, Readout, binding, feature_views, frozen_center, rows_for, train
from score_external import GZIP
from train_ridge import schedule

ROOT_OUT = ROOT / "center_conditioning"
SEED = 42
ARMS = ("raw", "zero_native")
PAIRS = (("raw_at_anchor", "zero_at_anchor"), ("raw_at_anchor", "raw"), ("zero_at_anchor", "zero_native"),
         ("raw_at_anchor", "frozen_history"), ("zero_at_anchor", "frozen_history"))


@torch.no_grad()
def inputs_at_anchor(blob, frozen, fold):
    h, b = (blob["shared"][k].cuda() for k in ("strong_state_history", "native"))
    reference = torch.stack([p["strict_full"] for p in blob["pred"].values()]).mean(0).cuda()
    x = blob["x"].cuda()
    rate = torch.tensor([r["rate"] for r in blob["rows"]], device=x.device)
    anchor = frozen_center(x, h, reference, b, rate, fold, SEED, frozen)
    views = feature_views(x, anchor, reference, b, rate)
    old = feature_views(x, h, reference, b, rate)
    for arm in ARMS:
        assert torch.equal(views[arm][:,-4:], old[arm][:,-4:])
        assert (views[arm]-old[arm]).square().mean().item() > 0
    return views, anchor


def main():
    torch.set_num_threads(4)
    blob, truth, models = binding()
    target = truth.cuda()
    ROOT_OUT.mkdir(exist_ok=True)
    pilot = ROOT/"pilot"
    pilot_receipt = read_json(pilot/"receipt.json")
    assert pilot_receipt["products"]["physical_leads.csv.gz"] == sha_file(pilot/"physical_leads.csv.gz")
    stamp = dict(reference=sha_file(ROOT/"binding.json"), code=sha_file(__file__),
                 pilot=sha_file(pilot/"receipt.json"), seed=SEED, updates=320,
                 factor="read actual frozen corrected history instead of its upstream history field",
                 available_inputs="same Native signed difference, history proxy and scale")
    lock = ROOT_OUT/"definition.json"
    if lock.exists():
        assert read_json(lock) == stamp
    else:
        write(lock, stamp)
    valid = []
    runs = {}
    for fold, groups in enumerate(FOLDS):
        fit, held = fold_arrays(blob["rows"], groups)
        z, base = inputs_at_anchor(blob, models, fold)
        order = schedule(fit, SEED)
        for arm in ARMS:
            folder = ROOT_OUT/f"fold{fold}_{arm}"
            folder.mkdir(exist_ok=True)
            if not (folder/"receipt.json").exists():
                write(folder/"batches.json", order)
                torch.manual_seed(SEED)
                train(z[arm], base, target, order, folder)
            stamp = read_json(folder/"receipt.json")
            chosen = folder/"step320.pt"
            assert chosen.is_file() and stamp["products"][chosen.name]==sha_file(chosen)
            assert read_json(folder/"batches.json")==order
            runs[folder.name] = sha_file(folder/"receipt.json")
            model = Readout().cuda().eval()
            model.load_state_dict(torch.load(chosen,map_location="cuda",weights_only=True))
            with torch.no_grad():
                prediction = (base[held]+model(z[arm][held])).cpu()
            for rate in (1,2):
                sel = [j for j,i in enumerate(held) if blob["rows"][i]["rate"]==rate]
                ids = [held[j] for j in sel]
                name = "raw_at_anchor" if arm=="raw" else "zero_at_anchor"
                valid.extend(rows_for([blob["rows"][j] for j in ids], {name:prediction[sel]}, truth[ids],
                                      SEED,320,"original","complete",rate*4))
            print("conditioned",fold,arm,flush=True)
    new = pd.DataFrame(valid)
    old = pd.read_csv(pilot/"physical_leads.csv.gz")
    old = old[(old.stage=="original") & (old.checkpoint==320)]
    raw = pd.concat((new,old),ignore_index=True)
    key=["file","origin","arm","stride"]
    assert not raw.duplicated([*key,"lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    new.to_csv(ROOT_OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    result=[]
    for stride, frame in ((0,raw),*raw.groupby("stride")):
        for metric in ("mse","dynamic","mean_field","lag1","lag4"):
            table = frame.groupby(["group","file","arm"])[metric].mean().unstack()
            assert len(table)==16
            for a,b in PAIRS:
                result.append(dict(stride=stride,metric=metric,arm=a,reference=b,**boot(table[[a,b]],gain)))
    scored=pd.DataFrame(result)
    scored.to_csv(ROOT_OUT/"paired.csv",index=False)
    write(ROOT_OUT/"receipt.json",dict(binding=sha_file(lock), runs=runs, rows=len(new), new_denoises=0,
           products={p.name:sha_file(p) for p in ROOT_OUT.glob("*.csv*")}))
    print(scored.query('stride == 0 and metric == "mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
