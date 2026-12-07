"""Test whether matched physical anchors and measured supervision recover transferable residuals."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from archive_older_sources import ISSUE
from episode_data import Support
from fit_crossfit_experts import OUT as EXPERTS
from fit_mixed_native import KEYS, packed, select
import fit_operator
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts
from fit_smoother import targets
from fit_support_budget import replace_errors
from fit_temporal_coverage import OUT as TIMES, old_bundles
from local_context_operator import observed_features, query_features
from measured_replay import EXPANDED, PIV, STRONG, cache, observations
from physical_scores import fit_scores
from probe_repeatability import PANEL_NAMES, load_panels
from regime_data import CENTER, HISTORY
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "joint_modalities"
SEED = 42
STEPS = (160, 480)
ARMS = ("joint_signed", "joint_absolute", "joint_blank", "numeric_signed", "measured_signed")


def order_for(source, seed, assignment):
    by_modality = {}
    for tag, table in source.groupby("modality", sort=True):
        banks = {}
        for name, rows in table.groupby("file"):
            banks[name] = [x.sort_values("rate").index.tolist() for _, x in rows.groupby("boundary")]
            assert all(tuple(source.loc[i, "rate"]) == (1, 2) for i in banks[name])
        by_modality[tag] = banks
    rng = np.random.default_rng(seed)
    all_draws = []
    for _ in range(STEPS[-1]):
        draw = []
        for modality, count in assignment.items():
            bank = by_modality[modality]
            draw.extend(i for key in rng.choice(sorted(bank), count, replace=False)
                        for i in bank[key][rng.integers(len(bank[key]))])
        assert len(draw) == 8
        all_draws.append(draw)
    return all_draws


def bind(x, h, b, anchor, y, rows, past, tag):
    rr = rows.copy()
    rr["modality"] = tag
    rate = torch.as_tensor(rr.rate.to_numpy(), device=x.device)
    q, d = query_features(x, anchor, h, b, rate)
    return dict(c=anchor, y=y, rows=rr, features=(*past, q, d))


def prior_piv():
    obs, identities = observations()
    labels, label_note = targets("measured")
    new, expanded_id = cache(EXPANDED, "target.json")
    assert read_json(EXPANDED/"target.json")["issue"] == identities["expanded_forecast"]
    for (scope, p), truth in zip(obs.items(), (labels, new["y"])):
        p["y"] = truth.cuda()
        p["x"] = p["x"].cuda().contiguous()
        p["refs"] = {k: v.cuda() for k, v in p["refs"].items()}
    note = PIV/"recenter"/"issue.json"
    record = read_json(note)
    file = CACHE/record["cache"]
    assert sha_file(file) == record["tensor"] and record["targets_read"] == 0
    centres = torch.load(file, map_location="cpu", weights_only=False)
    first = obs["measured_original"]["rows"]
    assert first[KEYS].to_dict("records") == [{k: r[k] for k in KEYS} for r in centres["rows"]]
    return obs, centres["centres"], dict(observed=identities, label=label_note,
                                          expanded_label=expanded_id, recenter=sha_file(note))


def numeric():
    panels, encoded, store = load_panels()
    historic, supplement = old_bundles()
    registered = read_json(ISSUE)
    file = CACHE/registered["file"]
    assert sha_file(file) == registered["tensor"]
    pack = torch.load(file, map_location="cpu", weights_only=False)
    assert historic["rows"][KEYS].to_dict("records") == [{k: r[k] for k in KEYS} for r in pack["rows"]]
    all_windows = packed((*encoded, historic))
    all_windows["x"] = torch.cat([*[p["x"] for p in panels], pack["x"].cuda()])
    all_windows["h"] = torch.cat([*[p["h"] for p in panels], pack["refs"][HISTORY].cuda()])
    all_windows["b"] = torch.cat([*[p["b"] for p in panels], pack["refs"]["native"].cuda()])
    note = EXPERTS/"42"/"receipt.json"
    proof = read_json(note)
    path = CACHE/proof["forecast_cache"]
    assert sha_file(path) == proof["forecast_sha256"] and not proof["stored_true_targets"]
    points = torch.load(path, map_location="cpu", weights_only=False)["folds"]
    return panels, encoded, all_windows, points, dict(data=store, older=supplement, experts=sha_file(note))


def select_with_fields(table, ordered):
    view = select(table, ordered)
    known = table["rows"][KEYS].assign(array_index=range(len(table["rows"])))
    idx = ordered.merge(known, on=KEYS, how="left", validate="one_to_one")["array_index"].tolist()
    return view, [table[k][idx] for k in ("x", "h", "b")]


def run():
    panels, encoded, source, experts, num_id = numeric()
    measured, recentered, piv_id = prior_piv()
    helper = Support()
    all_past = {s: tuple(torch.cat(z) for z in zip(*(observed_features(x, helper) for x in p["x"].split(8))))
                for s,p in measured.items()}
    references = checked(TIMES/"42", "physical_leads.csv.gz")
    fit_operator.STEPS = STEPS
    OUT.mkdir(parents=True, exist_ok=True)
    note = OUT/"definition.json"
    config = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"JOINT_MODALITY_PROTOCOL.md"), numerical=num_id,
                  measured=piv_id, trainer=sha_file(fit_operator.__file__), seed=42, phases=list(STEPS), variants=list(ARMS))
    if note.exists():
        assert read_json(note) == config
    else:
        write(note, config)

    rows, fits, registry = [], {}, []
    for fold, held in enumerate(FOLDS):
        held_out = experts[fold]
        idx = pd.DataFrame(held_out["sources"], columns=KEYS)
        n, (x, h, b) = select_with_fields(source, idx)
        numerical = bind(x, h, b, held_out["train_points"].mean(dim=1).cuda(), n["y"], idx, n["features"][:2], "numerical")
        p = measured["measured_original"]
        selected, _ = fold_arrays(p["rows"].to_dict("records"), held)
        m = bind(p["x"][selected], p["refs"][HISTORY][selected], p["refs"]["native"][selected],
                 recentered[str(fold)][selected,0].cuda(), p["y"][selected], p["rows"].iloc[selected],
                 tuple(v[selected] for v in all_past["measured_original"]), "measured")
        assert not set(m["rows"].group) & set(held) and not set(n["rows"].group) & set(held)
        combined = packed((numerical, m))
        registry.append(combined["rows"][["modality",*KEYS]].assign(fold=fold))
        sample = {
            "joint": order_for(combined["rows"], SEED+fold, {"numerical":2,"measured":2}),
            "numeric": order_for(combined["rows"], SEED+fold, {"numerical":4}),
            "measured": order_for(combined["rows"], SEED+fold, {"measured":4}),
        }

        holdouts = []
        for scope, p, f in zip(PANEL_NAMES, panels, encoded):
            _, j = fold_arrays(p["rows"].to_dict("records"), held)
            read = held_out["outer"][scope]
            assert p["rows"].iloc[j][KEYS].to_dict("records") == read["keys"]
            anchor = read["points"].mean(dim=1).cuda()
            pack = bind(p["x"][j], p["h"][j], p["b"][j], anchor, p["y"][j], p["rows"].iloc[j],
                        tuple(v[j] for v in f["features"][:2]), "numerical")
            holdouts.append((scope, pack, inputs(p, j)))
        for scope, p in measured.items():
            if scope == "measured_expanded" and fold != 0:
                continue
            if scope == "measured_original":
                _, j = fold_arrays(p["rows"].to_dict("records"), held)
                anchor = recentered[str(fold)][j,0].cuda()
                d = (anchor-p["refs"][STRONG][j]).square().mean((1,2,3,4)).sqrt().max()
                assert d < 2e-4
            else:
                j = list(range(len(p["x"])))
                anchor = p["refs"][STRONG]
            p0 = bind(p["x"][j], p["refs"][HISTORY][j], p["refs"]["native"][j], anchor, p["y"][j], p["rows"].iloc[j],
                      tuple(k[j] for k in all_past[scope]), "measured")
            holdouts.append((scope, p0, inputs(p, j)))
        for scope, pack, labels in holdouts:
            rows.extend(dict(r, scope=scope) for r in readouts(labels, pack["c"], "fixed_anchor", 0, 42,
                         pack["rows"].modality.iloc[0], fold))
        for arm in ARMS:
            key = f"{fold}/{arm}"
            design = replace_errors(combined, torch.abs) if arm == "joint_absolute" else combined
            mode = "solve_blank" if arm == "joint_blank" else "solve_aligned"
            loc = OUT/key
            fit_operator.train_model(design, mode, SEED, sample[arm.partition("_")[0]], loc, sha_file(note), False)
            fits[key] = sha_file(loc/"receipt.json")
            for step in STEPS:
                net = restore(loc, step)
                for scope, pack, meta in holdouts:
                    d = replace_errors(pack, torch.abs) if arm == "joint_absolute" else pack
                    result = predict(net, d, list(range(len(d["rows"]))), mode)
                    rows.extend(dict(r, scope=scope) for r in readouts(meta, result, arm, step, 42, d["rows"].modality.iloc[0], fold))
            print(fold, arm, "matched cross-modality fit complete", flush=True)
    raw = pd.DataFrame(rows)
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    refs = references[references.checkpoint.eq(0) & references.arm.isin((CENTER,"source_history"))]
    axes = pd.concat((raw, refs), ignore_index=True)
    pairs = [('joint_signed', b) for b in ("joint_blank", "joint_absolute", "numeric_signed", "measured_signed",
              "fixed_anchor", CENTER, "source_history")]
    pairs += [(a, "fixed_anchor") for a in ("numeric_signed", "measured_signed", "joint_blank")]
    summary = fit_scores(axes, pairs, STEPS)
    products = {"physical_leads.csv.gz":raw, "paired.csv":summary, "source.csv":pd.concat(registry,ignore_index=True)}
    for name, obj in products.items():
        obj.to_csv(OUT/name, index=False, compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json", dict(definition=sha_file(note), fits=fits, updates=len(fits)*STEPS[-1],
          new_native_denoises=0, new_confirmation_opened=0,
          products={k:sha_file(OUT/k) for k in products}))
    print(summary.query("checkpoint==480 & view=='full' & metric=='mse' & rate==0 & arm=='joint_signed'")[
        ["scope","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    run()
