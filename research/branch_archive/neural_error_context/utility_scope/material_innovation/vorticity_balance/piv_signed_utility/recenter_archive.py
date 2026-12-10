"""Archive each fixed measured anchor on all source observations, with no target access."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE, save
from acquire_poitiers import sha_file, write
from condition_issue import directions, native_defaults
from issue_centres import identity, load_centres, means, observed
from issue_history_response import PureHistory, load_responses
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "recenter"


@torch.inference_mode()
def main():
    configure()
    torch.set_num_threads(4)
    native_defaults()
    OUT.mkdir(exist_ok=True)
    packet, src = observed("measured")
    prior = load_centres("measured")
    response = load_responses()
    assert response["rows"] == packet["rows"] == prior["rows"]
    info = dict(code=sha_file(__file__), protocol=sha_file(ROOT / "RECENTER.md"), old_identity=identity(),
                observed=sha_file(src), folds=[list(g) for g in FOLDS], source_windows=len(packet["x"]))
    spec = OUT / "definition.json"
    if spec.exists():
        assert read_json(spec) == info
    else:
        write(spec, info)
    cache = DEV_CACHE / ("piv-fold-recenter-" + sha_file(spec)[:20] + ".pt")
    close = OUT / "issue.json"
    if close.exists():
        p = read_json(close)
        assert p["definition"] == sha_file(spec) and p["tensor"] == sha_file(cache)
        return
    q = pd.DataFrame(packet["rows"])
    preds = {}
    reports = []
    for fold, groups in enumerate(FOLDS):
        engine = PureHistory(fold)
        train, held = fold_arrays(packet["rows"], groups)
        values = {}
        for partition, indices in (("fit", train), ("held", held)):
            for r in (1, 2):
                select = [i for i in indices if q.loc[i, "rate"] == r]
                for start in range(0, len(select), 4):
                    s = select[start:start+4]
                    x = packet["x"][s].cuda().contiguous()
                    b, u = (packet["shared"][k][s].cuda() for k in ("native", "strong_state_history"))
                    v = torch.stack([m["strict_full"][s] for m in packet["pred"].values()]).mean(0).cuda()
                    a = engine.point(x, u, v, r)
                    if partition == "held":
                        delta = torch.stack([response[k][s].cuda() for k in ("strong_history", "upstream_history")])
                    else:
                        delta = engine.secant(x, r, directions(x, engine.path.helper)["aligned"])
                    mean, h = means((x, b, [packet["rows"][k] for k in s]), a, v, u, delta, fold, engine.path.helper)
                    pair = torch.stack((a+mean, a+h), dim=1).cpu()
                    for i, k in enumerate(s):
                        values[k] = pair[i]
        assert set(values) == set(range(len(q))) and not engine.path.native
        assert engine.path.center.issue.native is None and all(not m.source.spatial.engine.steps for m in engine.path.strict)
        a = torch.stack([values[i] for i in range(len(q))])
        expected = torch.stack((prior["anchor"] + prior["mean_native"], prior["anchor"] + prior["mean_history"]), dim=1)
        rms = (a - expected).square().mean((2,3,4,5)).sqrt()
        assert rms[held].max().item() < 2e-4
        p = q[["file","boundary","rate","group"]].copy()
        reports.append(p.assign(fold=fold, split=np.where(p.index.isin(held), "held", "fit"),
                                anchor_delta_rms=rms[:,0].numpy(), history_delta_rms=rms[:,1].numpy()))
        preds[str(fold)] = a
        print("fold", fold, "fit median", rms[train,0].median().item(), "held peak", rms[held].max().item(), flush=True)
    table = OUT / "parity.csv"
    pd.concat(reports, ignore_index=True).to_csv(table, index=False)
    save(dict(rows=packet["rows"], centres=preds), cache)
    write(close, dict(definition=sha_file(spec), cache=cache.name, tensor=sha_file(cache),
          parity=sha_file(table), new_native_denoises=0, targets_read=0, independent_confirmation_opened=0))


if __name__ == "__main__":
    main()
