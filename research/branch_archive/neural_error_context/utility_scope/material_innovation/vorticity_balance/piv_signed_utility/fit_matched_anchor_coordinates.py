"""Factor the training residue anchor and query anchor while keeping held forecasts fixed."""
import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE
from acquire_poitiers import sha_file, write
from fit_signed_state import (OUT as PILOT, ROOT, BASE, PURE, FOLDS, STEPS, SEED, anchors, encode, full_prediction,
                              inputs, load_head, readouts, schedule, train)
from ridge_data import fold_arrays
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import prepare
from train_prefix import configure
from utility_data import backtest, banks

OUT = ROOT / "anchor_factor"
ARMS = {"cross_cross": (False, False), "matched_query": (False, True),
        "matched_target": (True, False), "matched_both": (True, True)}


@torch.inference_mode()
def matched_queries(original, issued, helper):
    x = original["x"]
    b = original["refs"]["native"]
    rates = torch.as_tensor(original["rows"].rate.to_numpy(), device=x.device)
    error = torch.cat([backtest(x[j:j+8], helper) for j in range(0, len(x), 8)])
    data = {}
    for fold, pair in issued.items():
        center = pair[:, 0].cuda()
        history = pair[:, 1].cuda()
        data[int(fold)] = center, prepare(x, center, b, history, error, rates, "parallel")
    return data


def main():
    configure()
    torch.set_num_threads(4)
    original_replay = ROOT / "recenter/issue.json"
    stamp = read_json(original_replay)
    recentered = DEV_CACHE / stamp["cache"]
    assert sha_file(recentered) == stamp["tensor"] and stamp["targets_read"] == 0
    data, proof, helper = banks()
    anchors(data)
    encode(data, helper)
    a = data["old"]
    issued = torch.load(recentered, map_location="cpu", weights_only=False)
    assert [r["file"] for r in issued["rows"]] == a["rows"].file.tolist()
    options = matched_queries(a, issued["centres"], helper)
    OUT.mkdir(exist_ok=True)
    spec = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "ANCHOR_FACTOR.md"), anchor_receipt=sha_file(original_replay),
                pilot=sha_file(PILOT / "42" / "receipt.json"), source=proof, frozen_seed=SEED,
                steps=list(STEPS), arms={k:list(v) for k,v in ARMS.items()})
    definition = OUT / "definition.json"
    if definition.exists():
        assert read_json(definition) == spec
    else:
        write(definition, spec)
    lock = sha_file(definition)
    tasks = [("old", i, i, *fold_arrays(a["rows"].to_dict("records"), g)) for i, g in enumerate(FOLDS)]
    tasks.append(("expanded", 3, 0, list(range(len(a["x"]))), list(range(len(data["expanded"]["x"])))))
    records, fits = [], {}
    for tag, fold, anchor_fold, f, held in tasks:
        p = data[tag]
        common = inputs(p, held)
        ordinary = schedule(a, f, SEED+fold)
        if tag == "old":
            expect = (options[anchor_fold][0][held] - p["refs"][BASE][held]).square().mean().sqrt().item()
            assert expect < .0002
        for k in (BASE, PURE, "ordinary_ridge", "simple_refit", "strong_state_history"):
            records.extend(readouts(common, p["refs"][k][held], k, 0, SEED, tag, fold))
        for arm, (target_same, query_same) in ARMS.items():
            key = f"{fold}/{arm}"
            if not target_same and not query_same:
                folder = PILOT / "42" / str(fold) / "parallel"
                root = read_json(PILOT / "42" / "receipt.json")
                assert root["fits"][f"{fold}/parallel"] == sha_file(folder / "receipt.json")
                assert read_json(folder / "order.json") == ordinary
            else:
                folder = OUT / key
                base = options[anchor_fold][0] if target_same else a["encoded"]["parallel"][0]
                cues = options[anchor_fold][1] if query_same else a["encoded"]["parallel"][1]
                source = {**a, "encoded": {"parallel": (base, cues)}}
                train(source, ordinary, "parallel", folder, lock, SEED)
                fits[key] = sha_file(folder / "receipt.json")
            for j in STEPS:
                model = load_head(folder, j)
                field, _ = full_prediction(p, held, "parallel", model)
                records.extend(readouts(common, field, arm, j, SEED, tag, fold))
            print(tag, fold, arm, "fit/evaluated", flush=True)
    rows = pd.DataFrame(records)
    ids = ["panel", "file", "boundary", "rate", "arm", "checkpoint"]
    assert not rows.duplicated(ids + ["lead"]).any() and rows.groupby(ids).lead.nunique().eq(20).all()
    rows = rows.assign(first=rows.mse.where(rows.lead.eq(1)), early5=rows.mse.where(rows.lead.le(5)),
                       late5=rows.mse.where(rows.lead.ge(16)))
    filename = OUT / "physical_leads.csv.gz"
    rows.to_csv(filename, index=False, compression=GZIP)
    write(OUT / "receipt.json", dict(definition=lock, fits=fits, existing_control_fits=4, steps=len(fits)*STEPS[-1],
          new_native_denoises=0, independent_confirmation_opened=0, products={filename.name: sha_file(filename)}))


if __name__ == "__main__":
    main()
