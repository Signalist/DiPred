"""Measure what actually changes in training targets when frozen anchors are matched."""
import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE
from acquire_poitiers import sha_file, write
from fit_signed_state import BASE, PURE, FOLDS, ROOT, anchors
from ridge_data import fold_arrays
from run_innovations import read_json
from train_prefix import configure
from utility_data import banks

OUT = ROOT / "anchor_shift"


def tensor_energy(x):
    return x.square().mean((1,2,3,4))


@torch.inference_mode()
def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data, proof, _ = banks()
    anchor_receipt = anchors(data)
    old = data["old"]
    receipt = ROOT / "recenter/issue.json"
    r = read_json(receipt)
    path = DEV_CACHE / r["cache"]
    assert sha_file(path) == r["tensor"]
    new = torch.load(path, map_location="cpu", weights_only=False)
    rows = old["rows"]
    assert rows.file.to_list() == [v["file"] for v in new["rows"]]
    out = []
    for fold, group in enumerate(FOLDS):
        fit, hold = fold_arrays(rows.to_dict("records"), group)
        for part, ids in (("fit", fit), ("held", hold)):
            y, b = old["y"][ids], old["refs"]["native"][ids]
            a = rows.iloc[ids][["file", "group", "rate", "boundary"]].reset_index(drop=True)
            for side, key in enumerate((BASE, PURE)):
                before = old["refs"][key][ids]
                after = new["centres"][str(fold)][ids,side].cuda()
                e0, e1 = y-before, y-after
                motion0 = e0-e0.mean(2, keepdim=True)
                motion1 = e1-e1.mean(2, keepdim=True)
                values = (e0,e1,motion0,motion1,b-before,b-after,before-after)
                energies = torch.stack([tensor_energy(x) for x in values], dim=1).cpu().numpy()
                names = ["target_cross","target_matched","dynamic_cross","dynamic_matched",
                         "query_cross","query_matched","anchor_delta"]
                out.append(pd.concat((a, pd.DataFrame(energies,columns=names)),axis=1)
                           .assign(fold=fold, split=part, anchor=key))
    raw = pd.concat(out, ignore_index=True)
    raw.to_csv(OUT / "windows.csv", index=False)
    k = ["split","anchor","fold","file","rate"]
    avg = raw.groupby(k)[names].mean().groupby(level=["split","anchor","fold","rate"]).mean()
    for kind in ("target","dynamic","query"):
        avg[kind+"_delta_pct"] = 100*(1-avg[kind+"_matched"]/avg[kind+"_cross"])
    avg.reset_index().to_csv(OUT / "summary.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), source=proof, known_anchor=anchor_receipt,
          new_native_denoises=0, same_fold_fields=sha_file(receipt), independent_confirmation_opened=0,
          products={p.name: sha_file(p) for p in OUT.glob("*.csv")}))
    report = avg.groupby(level=["split","anchor","fold"]).mean()
    print(report[["target_delta_pct","dynamic_delta_pct","query_delta_pct","anchor_delta"]].round(6).to_string(),flush=True)


if __name__ == "__main__":
    main()
