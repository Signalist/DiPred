"""Read only the two already scored measured archives and create lawful support fields."""
import inspect
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE as DEV_CACHE
from acquire_poitiers import sha_file
from episode_data import Support
from fit_smoother import targets
from issue_centres import observed
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent
EXT = ROOT.parent / "expanded_piv"
SHARED = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "ordinary_logit", "strong_state_history",
          "empirical")
METHODS = ("full", "strict_full")


def pack(x, y, rows, ref):
    x = x.cuda()
    ref = {k: a.cuda() for k, a in ref.items()}
    ref["persistence"] = x[:, :, -1:].expand_as(x)
    rows = pd.DataFrame(rows).reset_index(drop=True)
    keys = ["file", "boundary", "rate"]
    assert not rows.duplicated(keys).any()
    assert rows.groupby(keys[:2]).rate.nunique().eq(2).all()
    assert x.shape == y.shape and all(x.shape == a.shape for a in ref.values())
    for _, pair in rows.groupby(keys[:2]):
        i, j = pair.sort_values("rate").index
        assert torch.equal(x[i, :, 1::2], x[j, :, -10:]) and torch.equal(y[i, :, 1::2], y[j, :, :10])
    return dict(x=x, y=y.cuda(), rows=rows, refs=ref)


def banks():
    base, path = observed("measured")
    y, labels = targets("measured")
    old_refs = {k: base["shared"][k] for k in SHARED}
    old_refs.update({k: base["pred"]["42"][k] for k in METHODS})
    n = EXT / "observed.json"
    o = read_json(n)
    issue = EXT / "issued.json"
    i = read_json(issue)
    target = EXT / "target.json"
    t = read_json(target)
    files = tuple(DEV_CACHE / v["path"] for v in (o, i, t))
    for f, key in zip(files, (o, i, t)):
        assert sha_file(f) == key["tensor"]
    assert i["observed"] == sha_file(n) and t["issue"] == sha_file(issue) and not i["target_values_read"]
    other_obs, new_pred, truth = [torch.load(p, map_location="cpu", weights_only=s == 2) for s, p in enumerate(files)]
    assert new_pred["rows"] == other_obs["rows"] and t["cross_original_exact_overlap"] == 0
    other_refs = {k: new_pred["pred"][k] for k in SHARED if k in new_pred["pred"]}
    other_refs.update({k: new_pred["pred"][f"{k}/42"] for k in METHODS})
    first = pack(base["x"], y, base["rows"], old_refs)
    second = pack(other_obs["x"], truth["y"], new_pred["rows"], other_refs)
    assert len(first["x"]) == 64 and len(second["x"]) == 32
    assert set(first["rows"].file).isdisjoint(second["rows"].file)
    assert set(first["rows"].group.astype(int)).isdisjoint(second["rows"].group.astype(int))
    support_source = Path(inspect.getfile(Support))
    namespace = Support.__init__.__globals__
    helper = Support()
    helper_proof = {"code": sha_file(support_source), "transition": sha_file(namespace["HIST"] / "history.pt"),
                    "history_reference": sha_file(helper.ff.tree_path)}
    return {"old": first, "expanded": second}, dict(old_issue=sha_file(path), old_targets=labels,
            expanded_observed=sha_file(n), expanded_issue=sha_file(issue), expanded_target=sha_file(target),
            support=helper_proof), helper


@torch.inference_mode()
def backtest(x, helper):
    result = []
    for cut in (8, 12, 16):
        predictor, _ = helper.forecasts(x[:, :, :cut].contiguous())
        assert predictor.shape == x[:, :, cut:cut+4].shape and torch.isfinite(predictor).all()
        result.append(x[:, :, cut:cut+4] - predictor)
    return torch.cat(result, dim=2)
