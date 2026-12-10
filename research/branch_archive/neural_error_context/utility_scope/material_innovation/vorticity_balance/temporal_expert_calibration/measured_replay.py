"""Replay frozen numerical specialists on already-opened measured cylinder archives."""

from pathlib import Path

import pandas as pd
from PIL import Image
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from analyze_alignment import render
from episode_data import Support
import extend_mixed_budget as budget
from fit_crossfit_experts import NAMES, OUT as CROSSFIT, SEEDS
from fit_mixed_native import KEYS
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts
from fit_smoother import targets
from issue_centres import load_centres, observed
from local_context_operator import observed_features, query_features
from match_ensemble_variance import OUT as ENSEMBLE
from physical_scores import fit_scores
from regime_data import CENTER, HISTORY
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
PIV = ROOT.parent / "piv_signed_utility"
EXPANDED = ROOT.parent / "expanded_piv"
OUT = ROOT / "measured_replay"
FOLD = 0
BASELINES = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical", "strong_state_history")
STRONG = "measured_mean"
NAMES_FOR_PLOT = {"native": "Native DiPred", "simple_refit": "SimpleRes", CENTER: "Native-aware release",
                  STRONG: "Frozen measured mean", "piv_mixed_signed": "Mixed signed",
                  "piv_times_mean": "Three-origin mean", "piv_seeds_mean": "Three-seed mean"}


def cache(root, name):
    note = root / name
    record = read_json(note)
    file = CACHE / record["path"]
    assert sha_file(file) == record["tensor"]
    return torch.load(file, map_location="cpu", weights_only=False), sha_file(note)


def observations():
    first, receipt = observed("measured")
    old = read_json(EXPANDED / "issued.json")
    new_x, obs_stamp = cache(EXPANDED, "observed.json")
    new_predictions, pred_stamp = cache(EXPANDED, "issued.json")
    assert old["observed"] == obs_stamp and old["target_values_read"] == 0
    assert new_x["rows"] == new_predictions["rows"]
    strong = load_centres("measured")
    keys = ["file", "boundary", "rate"]
    assert [tuple(r[k] for k in keys) for r in strong["rows"]] == [tuple(r[k] for k in keys) for r in first["rows"]]
    folder = PIV / "known_anchor"
    cached = read_json(folder / "issue.json")
    strong_file = CACHE / cached["cache"]
    assert sha_file(strong_file) == cached["tensor"] and cached["native_reused_only"]
    measured = torch.load(strong_file, map_location="cpu", weights_only=True)

    old_refs = {k: first["shared"][k] for k in BASELINES}
    new_refs = {k: new_predictions["pred"][k] for k in BASELINES}
    for label, arm in ((CENTER, "full"), (HISTORY, "strict_full")):
        old_refs[label] = torch.stack([first["pred"][str(seed)][arm] for seed in SEEDS]).mean(dim=0)
        new_refs[label] = torch.stack([new_predictions["pred"][f"{arm}/{seed}"] for seed in SEEDS]).mean(dim=0)
    old_refs[STRONG] = strong["anchor"] + strong["mean_native"]
    new_refs[STRONG] = measured[STRONG]
    cuts = {
        "measured_original": dict(x=first["x"], rows=pd.DataFrame(first["rows"]), refs=old_refs),
        "measured_expanded": dict(x=new_x["x"], rows=pd.DataFrame(new_x["rows"]), refs=new_refs),
    }
    assert set(cuts["measured_original"]["rows"].file).isdisjoint(cuts["measured_expanded"]["rows"].file)
    for view in cuts.values():
        assert not view["rows"].duplicated(keys).any()
        assert (view["rows"].dt == .02 * view["rows"].rate).all()
    return cuts, dict(old=sha_file(receipt), expanded_observed=obs_stamp,
                      expanded_forecast=pred_stamp, measured_reference=sha_file(folder / "issue.json"))


def models():
    baseline = read_json(ENSEMBLE / "receipt.json")
    lineage, systems = {}, []
    for seed in SEEDS:
        parent = budget.ROOT / f"budget_seed{seed}"
        result = {}
        for name in (*NAMES, "mixed_blank"):
            if name == "middle_signed" and seed == 42:
                path = CROSSFIT / "42" / "outer" / str(FOLD) / name
            elif name == "middle_signed":
                path = ENSEMBLE / "additional" / str(seed) / str(FOLD) / name
            else:
                path = parent / str(FOLD) / name
            mark = sha_file(path / "receipt.json")
            if name == "mixed_blank":
                assert read_json(parent / "receipt.json")["fits"][f"{FOLD}/{name}"] == mark
            else:
                key = f"{seed}/{FOLD}/{name}"
                assert baseline["updated_models"].get(key, baseline["reused_models"].get(key)) == mark
            lineage[f"{seed}/{name}"] = mark
            result[name] = restore(path, 960)
        systems.append(result)
    return systems, lineage


@torch.no_grad()
def issue(group, heads, helper):
    rates = torch.as_tensor(group["rows"].rate.to_numpy(), device="cuda")
    observations = group["x"].cuda().contiguous()
    points = {k: f.cuda() for k, f in group["refs"].items()}
    a, e = (torch.cat(q) for q in zip(*(observed_features(t, helper) for t in observations.split(8))))
    q, z = query_features(observations, points[CENTER], points[HISTORY], points["native"], rates)
    design = dict(c=points[CENTER], features=(a, e, q, z))
    cases, mixed = [], []
    for seed, keys in zip(SEEDS, heads):
        members = [predict(keys[arm], design, list(range(len(observations))), "solve_aligned") for arm in NAMES]
        blank = predict(keys["mixed_blank"], design, list(range(len(observations))), "solve_blank")
        mixed.append(members[-1])
        cases.extend(((seed, "piv_mixed_signed", members[-1]), (seed, "piv_mixed_blank", blank),
                      (seed, "piv_times_mean", torch.stack(members).mean(dim=0))))
    cases.append((42, "piv_seeds_mean", torch.stack(mixed).mean(dim=0)))
    return cases


def run():
    source, evidence = observations()
    heads, provenance = models()
    OUT.mkdir(parents=True, exist_ok=True)
    spec = OUT / "frozen.json"
    binding = dict(protocol=sha_file(ROOT/"PIV_REPLAY_PROTOCOL.md"), code=sha_file(__file__),
                   models=provenance, observations=evidence, selected_numeric_fold=FOLD)
    if spec.exists():
        assert read_json(spec) == binding
    else:
        write(spec, binding)
    helper = Support()
    issued = {name: issue(g, heads, helper) for name, g in source.items()}
    # Load the two previously scored truth archives only after all forecasts are fixed.
    old_truth, old_label = targets("measured")
    new_truth, new_label = cache(EXPANDED, "target.json")
    new_note = read_json(EXPANDED / "target.json")
    assert new_note["issue"] == evidence["expanded_forecast"] and new_note["cross_original_exact_overlap"] == 0
    rows = []
    for (scope, p), y in zip(source.items(), (old_truth, new_truth["y"])):
        assert y.shape == p["x"].shape
        p["y"] = y
        selected = inputs(p, list(range(len(y))))
        for seed, arm, result in (*issued[scope], *((42, name, v) for name, v in p["refs"].items())):
            rows.extend(dict(rec, scope=scope) for rec in readouts(selected, result, arm, 0, seed, "measured", FOLD))
    result = pd.DataFrame(rows)
    result = result.assign(first=result.mse.where(result.lead.eq(1)), early5=result.mse.where(result.lead.le(5)),
                           late5=result.mse.where(result.lead.ge(16)))
    indices = ["scope", *KEYS, "seed", "arm"]
    assert not result.duplicated(indices + ["lead"]).any() and result.groupby(indices).lead.nunique().eq(20).all()
    file = OUT / "physical_leads.csv.gz"
    result.to_csv(file, index=False, compression=GZIP)
    competitors = (CENTER, HISTORY, STRONG, "ordinary_ridge", "strong_state_history", "simple_refit", "native")
    pairs = [(a, b) for a in ("piv_mixed_signed", "piv_times_mean", "piv_seeds_mean") for b in competitors]
    pairs.extend((("piv_mixed_signed", "piv_mixed_blank"), ("piv_times_mean", "piv_mixed_signed"),
                  ("piv_times_mean", "piv_seeds_mean")))
    paired = fit_scores(result, pairs, (960,))
    paired.to_csv(OUT / "paired.csv", index=False)
    curves = []
    for (scope, rate), df in result[result.arm.isin(NAMES_FOR_PLOT)].groupby(["scope", "rate"]):
        frame = df.groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert frame.index.tolist() == list(range(1, 21))
        render(frame, NAMES_FOR_PLOT, OUT / f"{scope}_rate{rate}")
        curves.append(frame.reset_index().assign(scope=scope, rate=rate))
    pd.concat(curves, ignore_index=True).to_csv(OUT / "curves.csv", index=False)
    figures = sorted(OUT.glob("*.png"))
    assert len(figures) == 8 and all(Image.open(f).size == (1500, 600) for f in figures)
    products = (*figures, file, OUT/"paired.csv", OUT/"curves.csv")
    write(OUT / "receipt.json", dict(code=sha_file(__file__), frozen=sha_file(spec), truth=[old_label, new_label],
          windows=96, new_native_denoises=0, new_confirmation_opened=0, products={f.name: sha_file(f) for f in products}))
    q = paired.query("view == 'full' & rate==0 & metric=='mse'")
    print(q[q.arm.isin(("piv_mixed_signed", "piv_times_mean"))][
        ["scope", "arm", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]
    ].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
