"""Export additive formal data and index the existing screen and formal evidence."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import torch

from research.residual_20to20.models import PATCH, WIDTH
from .completion_data import CHANNELS, FIELDS, PLAN, formal_id, table, write_table
from .evaluate import METRICS, moments
from .export import spectral_fields
from .losses import ARMS
from .model import load_position
from .plot_data import LEADS, POSITIONS, read_manifest, save_npz
from .train import digest, known, publish_json


def file_record(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def coverage(prior, new_runs, case_outputs):
    all_runs = {**prior["runs"], **new_runs}
    for name, run in sorted(all_runs.items()):
        for case, context in prior["cases"].items():
            output = (context["outputs"][name] if name in prior["runs"] else case_outputs[case][name])
            shared = "../plot_data/" + context["shared"]
            path = ("../plot_data/" if name in prior["runs"] else "") + output["file"]
            for field in FIELDS:
                for component in CHANNELS:
                    for lead in range(1, 21):
                        fixed = field in ("truth", "dipred", "res")
                        yield dict(run_id=name, before="AVAILABLE" if name in prior["runs"] else "MISSING_RUN",
                                   status="AVAILABLE", position=run["position"], objective=run["objective"],
                                   phase=run["phase"], mode=run.get("mode"), seed=run["seed"],
                                   lambda_value=run["lambda_value"], rho_target=run["rho_target"],
                                   case=case, field=field, channel=component, lead=lead,
                                   file=shared if fixed else path,
                                   array_key=(field if field in ("truth", "dipred") else "truth,dipred")
                                   if fixed else output["key"])


def summary(report, root, candidates):
    rows = table(root / "formal/test_by_track_lead_channel.csv.gz")
    previous = table(report / "statistics/test_by_track_lead_channel.csv.gz")
    metrics = ("mse", "mse_calibrated", "native", "q", "a", "cosine")
    indexed = defaultdict(dict)
    for row in rows + previous:
        name = row["method"]
        if int(row["seed"]) == 42:
            name = name if name.startswith("full.") or name == "SimpleRes" else "full.42." + name
            indexed[name][row["file"], row["channel"], int(row["lead"])] = row
    tracks = sorted({r["file"] for r in rows})
    rng = np.random.default_rng(28393)
    samples = rng.integers(0, len(tracks), (5000, len(tracks)))
    leads, comparisons = [], []
    for name in sorted(candidates):
        for component in CHANNELS:
            for lead in range(1,21):
                evidence = [indexed[name][t, component, lead] for t in tracks]
                means = {k: float(np.mean([float(r[k]) for r in evidence])) for k in metrics}
                for baseline in ("full.42.B.rho.0", "SimpleRes"):
                    a = np.array([float(r["mse"]) for r in evidence])
                    b = np.array([float(indexed[baseline][t, component, lead]["mse"]) for t in tracks])
                    samples_pct = 100*(1-a[samples].mean(1)/b[samples].mean(1))
                    low, high = np.quantile(samples_pct, [.025, .975])
                    comparisons.append(dict(method=name, baseline=baseline, channel=component, lead=lead,
                                            gain_pct=100*(1-a.mean()/b.mean()), ci_low=low, ci_high=high,
                                            unit="trajectory", trials=len(samples)))
                leads.append(dict(method=name, channel=component, lead=lead, **means,
                                  native_gain_pct=100*(1-means["mse"]/means["native"]),
                                  directional_benefit=2*means["a"], amplitude_cost=means["q"]))
    write_table(root / "formal/test_by_lead_channel.csv", leads)
    write_table(root / "formal/paired_by_lead_channel.csv", comparisons)


@torch.inference_mode()
def export(run, original, raw, report, root):
    torch.set_num_threads(4)
    prior = read_manifest(report / "plot_data")
    new_receipts = {p.stem: json.loads(p.read_text()) for p in sorted((run / "receipts").glob("*.json"))}
    protocol = json.loads((run / "protocol_receipt.json").read_text())
    audit = json.loads((root / "formal/all_origin_receipt.json").read_text())
    track = audit["chosen_window_metrics"]
    assert set(track) == set(prior["cases"])
    assert all(set(groups) == set(new_receipts) for groups in track.values())
    all_runs, scans, same, representatives = {}, {}, {}, {}
    for letter, spec in PLAN["positions"].items():
        ids = [formal_id(spec["objective"], r) for r in spec["rho"]]
        same[letter] = formal_id(spec["objective"], PLAN["shared_rho"])
        scans[letter] = [PLAN["matched_control"], *ids]
        representatives[letter] = prior["best_validation"][letter]
        for name in ids:
            if name in prior["runs"]:
                continue
            receipt = new_receipts[name]
            all_runs[name] = dict(position=letter, original_position=POSITIONS[letter][0],
                                  objective=receipt["arm"], phase="full", mode=receipt["mode"],
                                  lambda_value=receipt["lambda"], rho_target=receipt["rho"],
                                  seed=receipt["seed"], update_count=receipt["steps_written"],
                                  validation_mse=receipt["validation_mse"],
                                  training_trace=f"training/{name}.csv.gz", weights_sha256=receipt["weights_sha256"])
    assert set(all_runs) == set(new_receipts)
    for folder in ("training", "validation", "formal", "diagnostics"):
        (root / folder).mkdir(parents=True, exist_ok=True)
    registry = []
    for name, info in all_runs.items():
        receipt = new_receipts[name]
        assert known(run, name) and audit["weights_sha256"][name] == receipt["weights_sha256"]
        reg = dict(id=name, seed=info["seed"], arm=info["objective"], phase=info["phase"],
                   position=info["original_position"], mode=info["mode"], rho=info["rho_target"],
                   lambda_value=info["lambda_value"], steps=info["update_count"], status=receipt["status"],
                   loss=ARMS[info["objective"]][1], validation_mse=info["validation_mse"],
                   trace_file=info["training_trace"])
        registry.append(reg)
        shutil.copyfile(run / "traces" / f"{name}.csv.gz", root / info["training_trace"])
    write_table(root / "formal/registry.csv", registry)
    publish_json(root / "formal/protocol_receipt.json", protocol)
    publish_json(root / "validation/final.json", new_receipts)
    fields, history, files, score_rows, analyses = {}, {}, {}, [], {}
    combined = {**prior["runs"], **all_runs}
    seed_best = {letter: min((n for n, info in combined.items()
                              if info["position"] == letter and info["seed"] == PLAN["seed"]
                              and info["phase"] == "full" and info["mode"] == "rho"
                              and info["objective"] in ARMS),
                             key=lambda n: (combined[n]["validation_mse"], n))
                 for letter in POSITIONS}
    chosen = set(representatives.values()) | set(seed_best.values()) | {PLAN["matched_control"], "full.42.P4-spectrum.rho.1",
                                               "full.42.P1-tail.rho.0.01", "full.42.P1-tail.projected.0.01"}
    models = {}
    for name in sorted(set(all_runs) | chosen):
        store = run if name in all_runs else original
        assert known(store, name)
        models[name] = load_position(store / "weights" / f"{name}.pt", "cpu")
    normalization = dict(mean=models[PLAN["matched_control"]].mean.flatten().tolist(),
                         scale=models[PLAN["matched_control"]].scale.flatten().tolist(),
                         residual_rms=float(models[PLAN["matched_control"]].rms))
    for name, model in models.items():
        assert model.mean.flatten().tolist() == normalization["mean"] and model.scale.flatten().tolist() == normalization["scale"], name
    old_scores = table(report / "plot_data/window_scores.csv.gz")
    baseline = {(r["case"], r["channel"], int(r["lead"])): (float(r["native_mse"]), float(r["simple_mse"]))
                for r in old_scores if r["run_id"] == "SimpleRes"}
    color = {}
    for case, meta in prior["cases"].items():
        start = meta["window_start"]
        with h5py.File(raw / meta["trajectory_id"], "r") as src:
            observed = np.stack([src[k][start:start+20] for k in CHANNELS]).astype(np.float32)
            t = src["t"][start:start+20]
            future = np.stack([src[k][start+20:start+40] for k in CHANNELS]).astype(np.float32)
        indices = np.arange(start, start+20)
        history_file = f"formal/{case}.history.npz"
        save_npz(root, history_file, dict(history_source=observed, history_time=t,
                                         history_frame_indices=indices), files)
        history[case] = dict(file=history_file, indices=indices.tolist(),
                             trajectory_id=meta["trajectory_id"], window_start=start)
        with np.load(report / "plot_data" / meta["shared"], allow_pickle=False) as z:
            np.testing.assert_array_equal(future, z["truth_source"], err_msg=case)
            base = torch.from_numpy(z["dipred"][None])
            truth = torch.from_numpy(z["truth"][None])
        observed_tensor = torch.from_numpy(np.ascontiguousarray(observed[None, :, :, ::2, ::2]))
        fields[case], analyses[case] = {}, {}
        grouped = defaultdict(dict)
        vlim = np.array(meta["color_abs_max"]["velocity"])
        rlim = np.array(meta["color_abs_max"]["residual"])
        shared_svd = f"diagnostics/{case}.shared.npz"
        save_npz(root, shared_svd, spectral_fields(dict(
            residual_gt=(truth-base)[0].numpy(), truth=truth[0].numpy(),
            dipred=base[0].numpy())), files)
        analyses[case]["shared"] = shared_svd
        for name, model in models.items():
            delta, shallow, deep = model(observed_tensor, base, features=True)
            raw_delta = delta[0].numpy()
            pred = (base + delta)[0].numpy()
            error = (truth - (base + delta))[0].numpy()
            if name in all_runs:
                info = all_runs[name]
                letter = info["position"]
                filename = f"formal/{case}.{letter}.npz"
                fields[case][name] = dict(file=filename, key=name)
                grouped[filename][name] = raw_delta
                alpha = np.clip(np.mean(new_receipts[name]["validation"]["a"], dtype=np.float64) /
                                max(np.mean(new_receipts[name]["validation"]["q"], dtype=np.float64),1e-30),0.,1.)
                numerical = moments(base, truth, delta, float(alpha))[0].numpy()
                np.testing.assert_allclose(numerical[..., :2], np.asarray(track[case][name])[..., :2],
                                           atol=2e-9, rtol=3e-5, err_msg=f"{case}/{name}")
                for c, channel in enumerate(CHANNELS):
                    for i, values in enumerate(numerical[c], 1):
                        row = dict(zip(METRICS, map(float, values)))
                        native, simple = baseline[case, channel, i]
                        score_rows.append(dict(case=case, run_id=name, channel=channel, lead=i, **row,
                                               native_gain_pct=100*(1-row["mse"]/native),
                                               simple_gain_pct=100*(1-row["mse"]/simple)))
                vlim = np.maximum(vlim, np.abs(pred).max((1,2,3)))
                rlim = np.maximum(rlim, np.maximum(np.abs(raw_delta), np.abs(error)).max((1,2,3)))
            if name in chosen or name in all_runs:
                spectra = spectral_fields(dict(corrector=raw_delta, pred_final=pred, error_after=error,
                                                latent_shallow=shallow[0].numpy(), latent_deep=deep[0].numpy()))
                if name in chosen:
                    spectra.update(latent_shallow=shallow[0].numpy(), latent_deep=deep[0].numpy())
                filename = f"diagnostics/{case}.{name}.npz"
                save_npz(root, filename, spectra, files)
                analyses[case][name] = filename
        for filename, arrays in grouped.items():
            save_npz(root, filename, arrays, files)
        color[case] = {"velocity": vlim.tolist(), "residual": rlim.tolist()}
    write_table(root / "formal/window_scores.csv.gz", score_rows)
    summary(report, root, {n for ids in scans.values() for n in ids} | set(representatives.values()) | set(seed_best.values()))
    refs = {"../plot_data/manifest.json", "../statistics/registry.csv", "../statistics/receipts.json",
            "../statistics/run.json", "../statistics/training/warm-P0.csv.gz"}
    for rel in ("window_scores.csv.gz", "test_by_lead_channel.csv", "test_by_track_lead_channel.csv.gz",
                "paired_by_lead_channel.csv", "all_origin_receipt.json", "registry.csv", "protocol_receipt.json"):
        files["formal/" + rel] = file_record(root / "formal" / rel)
    files["validation/final.json"] = file_record(root / "validation/final.json")
    for run_info in all_runs.values():
        rel = run_info["training_trace"]
        files[rel] = file_record(root / rel)
    coverage_rows = list(coverage(prior, all_runs, fields))
    write_table(root / "coverage_matrix.csv.gz", coverage_rows)
    files["coverage_matrix.csv.gz"] = file_record(root / "coverage_matrix.csv.gz")
    publish_json(root / "manifest.json", dict(
        schema=1, sources_base_commit=PLAN["base_commit"], leads=LEADS, channels=CHANNELS,
        files=files, references={rel: file_record(root / rel) for rel in sorted(refs)},
        new_runs=all_runs, case_outputs=fields, history=history, diagnostics=analyses,
        formal_scan=scans, representatives=representatives, matched_rho=same, best_validation_seed42=seed_best,
        normalizations=normalization, color_abs_max=color,
        spectrum=dict(patch_size=PATCH, channels=WIDTH, physical="lead × [component, dy, dx] × patch_y × patch_x",
                      latent="lead × learned_channel × patch_y × patch_x",
                      matrix="per lead, [32, 128], no field centering or normalization before analysis",
                      principal_angles="first four left singular vectors across adjacent lead pairs",
                      output_precision="float32 from float64 SVD"),
        model_shape=prior["model_shape"], source_shape=prior["source_shape"],
        steps=dict(warmup=[1,300], stage=[1,600], global_step="300 + step",
                   constraint_start=301, validation="pre-update per log, post-step-600 in validation/final.json",
                   lambda_rule="fixed per run; rho × mean(common MSE gradient norm)/mean(SVD gradient norm) on 8 warmed batches"),
        masks="Geometry and physical masks unavailable for these HDF5 windows. See plot_data for measurement_valid.",
        aliases=dict(gt="truth", backbone_pred="dipred", residual_gt="truth - dipred",
                     error_before="residual_gt", pred="dipred + corrector", error_after="truth - pred")))
    print(len(all_runs), len(score_rows), len(coverage_rows), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "original", "raw", "report", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    export(a.run, a.original, a.raw, a.report, a.output)


if __name__ == "__main__":
    main()
