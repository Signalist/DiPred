"""Issue and score frozen oscillator readouts on file-held PIV development data."""

import argparse
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
from PIL import Image
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from analyze_alignment import render
from audit_coverage import SOURCE, label
from audit_free_increments import diagnostics
from audit_local_opportunity import physical
from density_model import predict, prepare
from fit_boundary_oscillator import ANCHOR_LABEL, ARMS, FIXED, OUT as FITS, envelope, restore
from fit_coverage import records
from fit_dictionary import packet
from fit_dynamic_oscillator import directions
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_pairs import AUX, auxiliary
from hidden_cache import tensor_keys
from issue_base_broad import original_issued
from issue_conditioned import ContextIssuer
from issue_prospective_band import TIMES
from issue_source_anchors import reference_batch
from measured_replay import EXPANDED, STRONG, cache, observations
from oscillator_opportunity import extrapolate
from physical_scores import fit_scores
from probe_actuation import OUT as PROBE, describe, predict as predict_frequency
from regime_data import CENTER, HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP, METRICS
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "expanded_velocity"
PROTOCOL = ROOT / "EXPANDED_VELOCITY_PROTOCOL.md"
SEEDS = (42, 7, 109)
STEP = 480
SCOPE = "measured_expanded_file_held"
CASE_KEYS = ["file", "group", "boundary", "rate"]
DIAGNOSTICS = ("fixed_nominal_oracle", "anchored_nominal_oracle")
REFERENCES = ("native", "simple_refit", "strong_direct", "ordinary_ridge", "empirical",
              "strong_state_history", CENTER, HISTORY, STRONG)
PAIRS = [("anchored", r) for r in (ANCHOR_LABEL, FIXED, *ARMS[1:], *REFERENCES)]
PAIRS += [(a, ANCHOR_LABEL) for a in (FIXED, "fixed_activity", *DIAGNOSTICS)]
PAIRS += [("fixed_activity", FIXED), (DIAGNOSTICS[0], FIXED), (DIAGNOSTICS[1], "anchored")]
DISPLAY = {"native": "Native DiPred", "simple_refit": "SimpleRes", ANCHOR_LABEL: "Frozen expert mixture",
           "anchored": "Anchored neural oscillator", FIXED: "Fixed ordered oscillator",
           "fixed_activity": "Fixed activity oscillator"}


class SharedIssuer(ContextIssuer):
    def forecasts(self, x, rate):
        # HiddenIssuer.single_issue captures the shared denoising stages around this call.
        shared, seeds = self.engine(x, rate)
        history = torch.stack([seeds[str(s)]["strict_full"] for s in SEEDS]).mean(0)
        return shared["native"].to(x), history.to(x), shared["strong_state_history"].to(x)


def load_models():
    stems = [SharedIssuer(0, ("expert_aligned",))]
    stems.extend(ContextIssuer(fold, ("expert_aligned",)) for fold in range(1, len(FOLDS)))
    state = PROBE / "state.npz"
    assert verify(PROBE)["products"][state.name] == sha_file(state)
    parents = {seed: verify(FITS / str(seed)) for seed in SEEDS}
    aux = verify(AUX)
    systems, identity = [], {}
    with np.load(state, allow_pickle=False) as weights:
        for fold, stem in enumerate(stems):
            fit = {}
            for seed in SEEDS:
                fit[seed] = {}
                for arm in ARMS:
                    path = FITS / str(seed) / str(fold) / arm
                    assert sha_file(path / "receipt.json") == parents[seed]["products_by_fit"][f"{fold}/{arm}"]
                    fit[seed][arm] = restore(path, STEP)
                    identity[f"{fold}/{seed}/{arm}"] = sha_file(path / f"step{STEP}.pt")
            clock = {a: tuple(weights[f"{fold}_{a}_{i}"] for i in range(4)) for a in ("activity", "ordered")}
            systems.append((stem, auxiliary(fold, aux), clock, fit))
            identity[str(fold)] = stem.forecast_weights
    return systems, dict(readouts=identity, clocks=sha_file(state), auxiliary=sha_file(AUX / "receipt.json"))


@torch.inference_mode()
def read_fold(system, x, meta, rate, legal, stages):
    stem, aux, clock, heads = system
    panel = stem.bind(x, rate, legal, meta)
    context = stem.prepare_fields(panel, stages)
    scale = tuple(x.new_tensor(stem.standard[k]) for k in ("center", "scale"))
    current, point = packet(context, scale, None, stem.context_heads["expert_aligned"])
    base = prepare(current, point, x, aux)
    cadence = meta.rate.to_numpy()
    a, o = describe(x, cadence)
    frequency = {k: predict_frequency(clock[k], v) for k, v in (("activity", a), ("ordered", o))}
    # The nominal condition enters only two explicitly diagnostic forecasts.
    frequency["nominal"] = meta.forcing_hz.to_numpy()
    dev = {k: directions(base, {"oscillator": extrapolate(x, f, cadence).to(x)}) for k, f in frequency.items()}
    result = {ANCHOR_LABEL: point.cpu()}
    for arm, key in ((FIXED, "ordered"), ("fixed_activity", "activity"), (DIAGNOSTICS[0], "nominal")):
        delta = physical(dev[key].vectors["oscillator"] / 3, point)
        updated = point + envelope(delta, point.new_full((len(x),), .14), x.new_tensor(cadence))
        result[arm] = updated.cpu()
    for seed, models in heads.items():
        for arm, model in models.items():
            result[f"{arm}/{seed}"] = predict(model, dev["ordered"], arm)[0].cpu()
        result[f"{DIAGNOSTICS[1]}/{seed}"] = predict(models["anchored"], dev["nominal"], "anchored")[0].cpu()
    assert all(z.shape == x.shape and z.isfinite().all() for z in result.values())
    return result, frequency


@torch.no_grad()
def issue():
    receipt = OUT / "issue.json"
    if receipt.exists():
        read_issued()
        return
    archive, provenance = observations()
    panel = archive["measured_expanded"]
    x, meta = panel["x"], label(panel["rows"])
    registration = label(checked(SOURCE, "source_roster.csv"))
    assert set(meta.file).isdisjoint(registration.file)
    assert set(tensor_keys(x)).isdisjoint(tensor_keys(original_issued()["x"]))
    assert len(meta) == 32 and meta.file.nunique() == 8 and meta.groupby("file").size().eq(4).all()
    for fold, held in enumerate(FOLDS):
        training = registration[registration.fold.eq(fold)]
        assert set(meta.group).isdisjoint(held) and set(meta.group).issubset(training.group)
    OUT.mkdir(exist_ok=True)
    systems, weights = load_models()
    binding = dict(code=sha_file(__file__), protocol=sha_file(PROTOCOL), data=provenance, weights=weights,
                   source=sha_file(SOURCE / "receipt.json"), seeds=list(SEEDS), step=STEP, native_steps=TIMES)
    # Persist the source and weight identities before processing any query windows.
    write(OUT / "locked.json", binding)
    stored = {f: defaultdict(dict) for f in range(len(FOLDS))}
    ledgers, clocks, total = [], [], 0
    first = systems[0][0]
    engines = [s[0].pure for s in systems]
    for cadence, members in meta.groupby("rate"):
        rate = int(cadence)
        for ids in np.array_split(members.index.to_numpy(), len(members) // 4):
            past = x[ids].cuda().contiguous()
            rows = meta.iloc[ids].reset_index(drop=True)
            torch.cuda.synchronize()
            start = perf_counter()
            (native, history, upstream), stages = first.single_issue(past, rate)
            torch.cuda.synchronize()
            issued = perf_counter()
            engine = first.engine.spatial.engine
            used = engine.reference.denoises
            assert engine.steps == TIMES and used == 4 * len(ids)
            total += used
            difference = (native.cpu() - panel["refs"]["native"][ids]).square().mean((1, 2, 3, 4)).sqrt()
            assert difference.max() < 2e-4
            # The original fold-specific centre computation uses the same shared Native output.
            centers = reference_batch(past, rate, native, history, upstream, engines)
            for fold, (system, center) in enumerate(zip(systems, centers)):
                legal = native, history, center[:, 0].to(past)
                values, frequency = read_fold(system, past, rows, rate, legal, stages)
                for arm, v in values.items():
                    stored[fold][arm].update(zip(ids.tolist(), v))
                clocks.append(rows[CASE_KEYS].assign(fold=fold, **frequency))
            torch.cuda.synchronize()
            elapsed = perf_counter() - issued
            ledgers.append(rows[CASE_KEYS].assign(native_parity_rms_m_s=difference.numpy(), denoises=4,
                batch_size=len(ids), issue_ms_per_window=(issued-start)*1000/len(ids),
                all_fold_readouts_ms_per_window=elapsed*1000/len(ids)))
            print(f"Issued {total//4}/{len(meta)} windows at rate {rate}, Native parity {difference.max():.3g} m/s",
                  flush=True)
    assert total == 4 * len(meta)
    folded = {fold: {arm: torch.stack([v[j] for j in range(len(meta))]) for arm, v in points.items()}
              for fold, points in stored.items()}
    result = {arm: torch.stack([points[arm] for points in folded.values()]).mean(0) for arm in folded[0]}
    for arm in (*ARMS, DIAGNOSTICS[1]):
        result[arm] = torch.stack([result[f"{arm}/{seed}"] for seed in SEEDS]).mean(0)
        for points in folded.values():
            points[arm] = torch.stack([points[f"{arm}/{seed}"] for seed in SEEDS]).mean(0)
    result.update({r: panel["refs"][r] for r in REFERENCES})
    ledger = pd.concat(ledgers, ignore_index=True)
    ledger.to_csv(OUT / "native_ledger.csv", index=False)
    pd.concat(clocks, ignore_index=True).to_csv(OUT / "frequency.csv", index=False)
    fingerprint = sha_file(OUT / "locked.json")
    tensor = CACHE / f"expanded-velocity-{fingerprint[:20]}-issued.pt"
    save(dict(rows=meta.to_dict("records"), predictions=result, folds=folded), tensor)
    write(receipt, dict(lock=fingerprint, cache=tensor.name, tensor=sha_file(tensor),
                       native_denoises=total, windows=len(x), originals=meta.file.nunique(), targets_read=0,
                       independent_confirmation_opened=0, weight_updates=0,
                       ledger=sha_file(OUT / "native_ledger.csv"), frequency=sha_file(OUT / "frequency.csv")))


def read_issued():
    lock, r = OUT / "locked.json", read_json(OUT / "issue.json")
    binding = read_json(lock)
    assert r["lock"] == sha_file(lock) and binding["protocol"] == sha_file(PROTOCOL)
    path = CACHE / r["cache"]
    assert r["tensor"] == sha_file(path) and r["targets_read"] == 0
    assert r["ledger"] == sha_file(OUT / "native_ledger.csv") and r["frequency"] == sha_file(OUT / "frequency.csv")
    # This locally issued archive includes float-valued row metadata from the pinned source.
    return torch.load(path, map_location="cpu", weights_only=False), binding, r


def score():
    issued, binding, r = read_issued()
    target = read_json(EXPANDED / "target.json")
    assert target["issue"] == binding["data"]["expanded_forecast"] and target["cross_original_exact_overlap"] == 0
    future, target_id = cache(EXPANDED, "target.json")
    y = future["y"]
    meta = pd.DataFrame(issued["rows"])
    assert y.shape == (len(meta), 2, 20, 32, 64) and target["rows"] == len(meta)
    rows = [dict(row, case=str(row["group"]), actual_dt_s=row["dt"], source_equivalent_dt_s=row["dt"])
            for row in issued["rows"]]
    batch = SimpleNamespace(rows=rows, target=y, mask=torch.ones_like(y[:, 0], dtype=torch.bool))
    physical_rows = []
    for fold, group in ((-1, issued["predictions"]), *issued["folds"].items()):
        for key, point in group.items():
            arm, _, seed = key.partition("/")
            checkpoint = STEP if arm in (*ARMS, DIAGNOSTICS[1]) else 0
            physical_rows.extend(dict(v, fold=fold, scope=SCOPE) for v in
                                 records(batch, point, SCOPE, arm, checkpoint, int(seed or 0)))
    full = with_columns(pd.DataFrame(physical_rows))
    keys = ["file", "boundary", "rate", "arm", "seed", "fold"]
    assert not full.duplicated([*keys, "lead"]).any() and full.groupby(keys).lead.nunique().eq(20).all()
    full.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    main = full.query("fold == -1 and seed == 0")
    # Repeat reference rows in each frozen sensitivity table, keeping the ensemble as the primary result.
    common = main[~main.arm.isin((*ARMS, DIAGNOSTICS[1]))]
    file = main.groupby(["file", "group", "rate", "arm"], as_index=False)[list(METRICS)].mean()
    file.to_csv(OUT / "file_scores.csv", index=False)
    file.groupby("arm")[list(METRICS)].mean().to_csv(OUT / "absolute_scores.csv")
    by = [fit_scores(main, PAIRS, (STEP,)).assign(population="all")]
    low = meta.loc[meta.forcing_hz.le(.6), "file"]
    for name, v in (("low_forcing", main[main.file.isin(low)]), ("high_forcing", main[~main.file.isin(low)])):
        by.append(fit_scores(v, PAIRS, (STEP,)).assign(population=name))
    paired = pd.concat(by, ignore_index=True)
    paired.to_csv(OUT / "paired.csv", index=False)
    seed_scores = [fit_scores(pd.concat((common, full.query("fold == -1 and seed == @s"))), PAIRS, (STEP,)).assign(seed=s)
                   for s in SEEDS]
    pd.concat(seed_scores).to_csv(OUT / "by_seed.csv", index=False)
    baseline = main[main.arm.isin(REFERENCES)]
    folds = [fit_scores(pd.concat((baseline, full.query("fold == @f and seed == 0"))), PAIRS, (STEP,)).assign(fold=f)
             for f in range(len(FOLDS))]
    pd.concat(folds).to_csv(OUT / "by_fold.csv", index=False)
    signed = []
    p = issued["predictions"][ANCHOR_LABEL].double()
    panel = SimpleNamespace(data={"rows": meta}, scope=SCOPE)
    for arm in (*ARMS, FIXED, "fixed_activity", *DIAGNOSTICS):
        delta = issued["predictions"][arm].double() - p
        assert delta.mean(2).abs().max() < 2e-7
        diagnostics(signed, panel, arm, -1, y.double() - p, delta)
    actions = pd.concat(signed, ignore_index=True)
    np.testing.assert_allclose(actions.reference_mse - actions.twice_alignment + actions.action_energy,
                               actions.corrected_mse, rtol=1e-10, atol=1e-12)
    actions.to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    curves = []
    for rate, part in main[main.arm.isin(DISPLAY)].groupby("rate"):
        lead = part.groupby(["file", "arm", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        assert lead.index.tolist() == list(range(1, 21))
        render(lead, DISPLAY, OUT / f"rate{rate}")
        curves.append(lead.reset_index().assign(rate=rate))
    pd.concat(curves).to_csv(OUT / "curves.csv", index=False)
    pictures = list(OUT.glob("*.png"))
    assert len(pictures) == 4 and all(Image.open(f).size == (1500, 600) for f in pictures)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), issue=sha_file(OUT / "issue.json"), targets=target_id,
                 native_denoises=r["native_denoises"], windows=r["windows"], originals=r["originals"], group_held=False,
                 file_held=True, independent_confirmation_opened=0, nominal_diagnostics=list(DIAGNOSTICS))
    print(paired.query("rate == 0 and view == 'full' and metric == 'mse'")
          [["population", "arm", "reference", "effect_pct", "group_lo", "group_hi"]].round(6).to_string(index=False),
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("issue", "score"))
    stage = parser.parse_args().stage
    configure()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    (issue if stage == "issue" else score)()
