"""Export or read weight-free numerical data for the SVD position figures."""
import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .verify import digest

POSITIONS = {
    "A": (1, "Corrector 浅层特征"),
    "B": (2, "Corrector 深层 latent"),
    "C": (3, "Corrector 输出残差"),
    "D": (4, "最终预测场"),
}
LEADS = [4, 8, 12, 16, 20]
FIGURES = {
    "1": {"positions": list(POSITIONS), "reference": "SimpleRes", "selection": "best_validation"},
    "2": {"positions": list(POSITIONS), "quantity": "corrector", "reference": "SimpleRes"},
    "3": {"positions": list(POSITIONS), "quantity": "pred_final", "reference": "SimpleRes"},
    "4": {"positions": list(POSITIONS), "quantity": "error_after", "reference": "SimpleRes"},
    "6": {"positions": list(POSITIONS), "quantity": ["training_mse", "validation_mse_pre_update",
                                                    "svd_loss", "total_loss"],
          "unconstrained_training": ["screen.42.B.rho.0", "full.42.B.rho.0"]},
}
EVIDENCE = {
    "registry": "registry.csv",
    "lambda_rho_validation": "screen_grid.csv",
    "selection_window_scores": "selection_scores.csv.gz",
    "calibration_gradient_batches": "calibration_batches.csv.gz",
    "formal_test_by_track_seed_lead_channel": "test_by_track_lead_channel.csv.gz",
    "formal_test_by_lead_channel": "test_by_lead_channel.csv",
    "formal_test_metrics": "test_metrics.csv",
    "formal_paired_effects": "paired.csv",
    "formal_seed_effects": "paired_seed.csv",
}


def read_manifest(root):
    return json.loads((root / "manifest.json").read_text())


def read_case(root, case_id, run_id):
    """Return the six physical rows and common grid for any supported window."""
    manifest = read_manifest(root)
    case = manifest["cases"][case_id]
    entry = case["outputs"][run_id]
    with np.load(root / case["shared"], allow_pickle=False) as shared:
        fields = {name: shared[name] for name in shared.files}
    with np.load(root / entry["file"], allow_pickle=False) as shard:
        corrector = shard[entry["key"]]
    fields.update(corrector=corrector, pred_final=fields["dipred"] + corrector)
    fields.update(res=fields["truth"] - fields["dipred"],
                  error_after=fields["truth"] - fields["pred_final"])
    return fields, case, manifest["runs"][run_id]


def choose_windows(records, evaluation):
    """Fixed, descriptive cases from a single pre-existing formal candidate."""
    scored = []
    for record in records:
        path = evaluation / "per_origin" / Path(record["file"]).with_suffix(".npz")
        with np.load(path, allow_pickle=False) as data:
            reference = data["Native@0"][..., 0].mean((1, 2), dtype=np.float64)
            corrected = data["P1-teacher.rho.3@42"][..., 0].mean((1, 2), dtype=np.float64)
            for start, gain in zip(data["starts"], 100 * (1 - corrected / reference)):
                scored.append((float(gain), record["file"], int(start), record))
    options = (
        ("failure", [x for x in scored if x[0] < 0], .10),
        ("improvement", [x for x in scored if x[0] > 0], .90),
        ("typical", scored, .50),
    )
    used = set()
    for label, candidates, quantile in options:
        choices = [x for x in candidates if x[1] not in used]
        if not choices:
            raise ValueError(f"No measured trajectory satisfies {label}")
        target = np.quantile([x[0] for x in choices], quantile)
        gain, file, start, record = min(choices, key=lambda x: (abs(x[0]-target), x[1], x[2]))
        used.add(file)
        yield label, record, start, gain


def save_npz(root, name, arrays, files):
    path = root / name
    np.savez_compressed(path, **arrays)
    if path.stat().st_size >= 40_000_000:
        raise ValueError(f"Shard exceeds 40 MB: {path}")
    files[name] = dict(bytes=path.stat().st_size, sha256=digest(path),
                       arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype))
                               for k, v in arrays.items()})


def spectral_arrays(name, field, tensors, latent=False):
    from research.residual_20to20.models import pack
    import torch

    matrix = field.reshape(20, 32, -1) if latent else pack(
        torch.from_numpy(field.transpose(1, 0, 2, 3))).numpy().reshape(20, 32, -1)
    sigma = np.linalg.svd(matrix.astype(np.float64), compute_uv=False)
    power = sigma ** 2
    energy = np.cumsum(power, axis=1) / np.maximum(power.sum(axis=1, keepdims=True), 1e-30)
    tensors[name + "__sigma"] = sigma.astype(np.float32)
    tensors[name + "__cum_energy"] = energy.astype(np.float32)


def read_registry(stats):
    with (stats / "registry.csv").open() as f:
        return {row["id"]: row for row in csv.DictReader(f)}


def metadata(row, receipt, letter):
    return dict(position=letter, original_position=int(row["position"]), objective=row["arm"],
                phase=row["phase"], mode=row["mode"], lambda_value=float(row["lambda_value"]),
                rho_target=float(row["rho"]) if row["rho"] else None, seed=int(row["seed"]),
                update_count=int(row["steps"]), validation_mse=float(row["validation_mse"]),
                training_trace="../statistics/" + row["trace_file"],
                weights_sha256=receipt["weights_sha256"])


def rankings(configs):
    groups = defaultdict(list)
    for name, c in configs.items():
        if c["phase"] == "full" and c["mode"] == "rho" and c["position"] in POSITIONS:
            if c["objective"] == "P2-time":
                continue
            groups[(c["position"], name.split(".", 2)[2])].append((name, c))
    best = {}
    matched = {}
    for letter, (position, _) in POSITIONS.items():
        choices = [(np.mean([c["validation_mse"] for _, c in rows]), key, rows)
                   for (p, key), rows in groups.items() if p == letter and len(rows) == 3]
        _, _, winner = min(choices, key=lambda x: (x[0], x[1]))
        best[letter] = next(name for name, c in winner if c["seed"] == 42)
        candidates = [(name, c) for name, c in configs.items()
                      if c["position"] == letter and c["original_position"] == position
                      and c["phase"] == "screen" and c["mode"] == "rho"
                      and c["rho_target"] == .12 and c["objective"] != "P2-time"]
        matched[letter] = min(candidates, key=lambda x: (x[1]["validation_mse"], x[0]))[0]
    return best, matched


def export(run, cache, raw, report):
    import h5py
    import torch

    from research.structured_residual.core import SOURCE_PROTOCOL
    from .evaluate import STATE, initialize, moments, predict, read_source
    from .model import load_position
    from .losses import PROTOCOL
    from .train import publish_json

    torch.set_num_threads(4)
    stats = report / "statistics"
    root = report / "plot_data"
    root.mkdir(exist_ok=True, parents=True)
    receipts = json.loads((stats / "receipts.json").read_text())
    position_keys = {p: key for key, (p, _) in POSITIONS.items()}
    configs = {
        name: metadata(row, receipts[name], position_keys.get(int(row["position"]), "control"))
        for name, row in read_registry(stats).items()
        if row["status"] == "ok" and row["phase"] != "warm"
        and (int(row["position"]) in position_keys or row["arm"] == "B")
    }
    best, matched = rankings(configs)
    for alias, seed in (("SimpleRes", 42), ("SimpleRes-cal", 42)):
        frozen = json.loads((run / "freeze.json").read_text())["baseline"][str(seed)]
        configs[alias] = dict(position="legacy", seed=seed, lambda_value=0.,
                              rho_target=0., phase="historical", objective=alias,
                              weights_sha256=frozen["checkpoint_sha256"])
    models = {}
    for name, config in configs.items():
        if config["phase"] == "historical":
            continue
        path = run / "weights" / (name + ".pt")
        if digest(path) != config["weights_sha256"]:
            raise ValueError(f"Changed checkpoint {name}")
        models[name] = ("position", load_position(path, "cpu"), 1., 1.)
    initialize(run, cache, 4, methods={(name, 42) for name in ("SimpleRes", "SimpleRes-cal")})
    for name in ("SimpleRes", "SimpleRes-cal"):
        models[name] = STATE["models"][(name, 42)]

    steps = {name: dict(warmup_end=PROTOCOL["warm_steps"],
                        constraint_start=PROTOCOL["warm_steps"] + 1 if cfg["lambda_value"] > 0 else None,
                        logged_step_base=PROTOCOL["warm_steps"], validation_timing="pre_update")
             for name, cfg in configs.items() if cfg["phase"] != "historical"}
    cases, files = {}, {}
    index = (run / "test" / "per_origin")
    historical = json.loads(SOURCE_PROTOCOL.read_text())["records"]["test"]
    template = [("u", 0), ("v", 1)]
    score_rows = []
    with torch.inference_mode():
        for case_id, record, start, gain in choose_windows(historical, run / "test"):
            file = record["file"]
            _, cached, _ = read_source(record, cache, raw)
            base = cached[start:start+1].contiguous()
            with h5py.File(raw / file, "r") as data:
                source = np.stack([data[k][start:start+40] for k in ("u", "v")]).astype(np.float32)
                x, y, time = data["x"][:], data["y"][:], data["t"][start:start+40]
                masks = {key: data[key][:] for key in ("geometry_mask", "solid_mask", "fluid_mask")
                         if key in data and data[key].shape == x.shape}
            model_grid = np.ascontiguousarray(source[:, :, ::2, ::2])
            history, truth = torch.from_numpy(model_grid[None]).split(20, dim=2)
            common = dict(truth=truth[0].numpy(), dipred=base[0].numpy(),
                          truth_source=source[:, 20:], x_source=x, y_source=y,
                          x=x[::2, ::2], y=y[::2, ::2], target_time=time[20:],
                          frame_indices=np.arange(start+20, start+40),
                          measurement_valid=np.isfinite(source[:, 20:]).all(axis=0)[:, ::2, ::2])
            common.update({key: value[::2, ::2] for key, value in masks.items()})
            for label, value in (("truth", common["truth"]), ("dipred", common["dipred"]),
                                 ("res", common["truth"]-common["dipred"])):
                spectral_arrays(label, value, common)
            shared = case_id + ".shared.npz"
            save_npz(root, shared, common, files)
            case = dict(trajectory_id=file, window_start=start, forecast_start=start+20,
                        geometry="NACA4418 foil wake", reynolds=record["re"], aoa=record["aoa"],
                        source_mask_keys=sorted(masks), example_gain_vs_dipred_pct=gain,
                        dt=float(np.median(np.diff(time))), frame_indices=common["frame_indices"].tolist(),
                        shared=shared, outputs={})
            cases[case_id] = case
            native = moments(base, truth, torch.zeros_like(base), 0.)[0].numpy()[..., 0]
            simple_delta, _, _ = predict(models["SimpleRes"], history, base)
            simple = moments(base, truth, simple_delta, 1.)[0].numpy()[..., 0]
            groups = defaultdict(dict)
            vlim = np.max(np.abs(np.stack((common["truth"], common["dipred"]))), axis=(0, 2, 3, 4))
            rlim = np.max(np.abs(common["truth"]-common["dipred"]), axis=(1, 2, 3))
            with np.load(index / Path(file).with_suffix(".npz")) as archived:
                for i, (name, config) in enumerate(configs.items()):
                    delta, shallow, deep = predict(models[name], history, base, features=True)
                    values = delta[0].numpy()
                    final = common["dipred"] + values
                    error = common["truth"] - final
                    result = moments(base, truth, delta, 1.)[0].numpy()
                    if config["phase"] in ("full", "historical"):
                        if config["phase"] == "historical":
                            key = name
                        else:
                            key = name.split(".", 2)[2]
                        frozen = archived[f"{key}@{config['seed']}"][start, ..., 0]
                        np.testing.assert_allclose(result[..., 0], frozen, atol=2e-8, rtol=2e-5)
                    group = config["position"] + "." + config["phase"]
                    shard = f"{case_id}.{group}.npz"
                    key = f"k{i:03}"
                    arrays = groups[shard]
                    arrays[key] = values
                    case["outputs"][name] = dict(file=shard, key=key)
                    for qty, field in (("corrector", values), ("pred_final", final), ("error_after", error)):
                        spectral_arrays(key + "__" + qty, field, arrays)
                    if config["position"] in ("A", "B"):
                        tap = shallow if config["position"] == "A" else deep
                        spectral_arrays(key + "__tap", tap[0].numpy(), arrays, latent=True)
                    vlim = np.maximum(vlim, np.max(np.abs(final), axis=(1, 2, 3)))
                    rlim = np.maximum(rlim, np.max(np.abs(np.stack((values, error))), axis=(0, 2, 3, 4)))
                    for channel, c in template:
                        for lead, row in enumerate(result[c], 1):
                            err, _, q, a, cosine, _, _, relative = map(float, row)
                            score_rows.append(dict(case=case_id, run_id=name, lead=lead, channel=channel,
                                                   mse=err, native_mse=float(native[c, lead-1]),
                                                   simple_mse=float(simple[c, lead-1]),
                                                   native_gain_pct=100*(1-err/float(native[c, lead-1])),
                                                   simple_gain_pct=100*(1-err/float(simple[c, lead-1])),
                                                   q=q, a=a, cosine=cosine, relative_l2=relative))
            for name, arrays in groups.items():
                save_npz(root, name, arrays, files)
            case["color_abs_max"] = {"velocity": vlim.tolist(), "residual": rlim.tolist()}
            print(case_id, file, start, gain, len(configs), flush=True)
    with gzip.open(root / "window_scores.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    scores = root / "window_scores.csv.gz"
    files[scores.name] = dict(bytes=scores.stat().st_size, sha256=digest(scores), rows=len(score_rows))
    trace_names = sorted({x["training_trace"] for x in configs.values() if "training_trace" in x}
                         | {"../statistics/training/warm-P0.csv.gz"})
    evidence = {key: "../statistics/" + value for key, value in EVIDENCE.items()}
    dependencies = {name: dict(bytes=(root / name).stat().st_size, sha256=digest(root / name))
                    for name in [*evidence.values(), *trace_names]}
    publish_json(root / "manifest.json", dict(
        schema=1, leads=LEADS, positions=POSITIONS, figures=FIGURES, channels=["u", "v"],
        model_shape=[2, 20, 32, 64], source_shape=[2, 20, 64, 128], dtype="float32",
        units="native PIV physical scale; HDF5 has no per-variable unit attributes",
        mask="measurement_valid indicates finite source observations; no inferred solid boundary",
        style=dict(cmap="RdBu_r", limits="symmetric max-abs by case/channel/quantity across all runs and 20 frames",
                   clipping_fraction=0., orientation="original x/y coordinates", interpolation="none"),
        sample_rule="Fixed P1-teacher rho=3 seed 42 vs Native on historical windows: 10th percentile of negative gains, 90th percentile of positive gains, median of remaining trajectories. Distinct tracks; descriptive only.",
        simple_res="SimpleRes", best_validation=best, matched_rho=dict(target=.12, phase="screen", runs=matched),
        phase_steps=steps, cases=cases, runs=configs, evidence=evidence, dependencies=dependencies, files=files))
    verify(root)


def verify(root):
    manifest = read_manifest(root)
    for name, entry in {**manifest["files"], **manifest["dependencies"]}.items():
        path = root / name
        assert path.stat().st_size == entry["bytes"] and digest(path) == entry["sha256"], name
        if name.endswith(".npz"):
            with np.load(path, allow_pickle=False) as shard:
                assert set(shard.files) == set(entry["arrays"]), name
                for key in shard.files:
                    a = shard[key]
                    assert list(a.shape) == entry["arrays"][key]["shape"] and str(a.dtype) == entry["arrays"][key]["dtype"]
                    assert np.isfinite(a).all(), (name, key)
    assert manifest["figures"] == FIGURES
    expected = set(manifest["runs"])
    for case_id, case in manifest["cases"].items():
        assert set(case["outputs"]) == expected
        assert case["frame_indices"] == list(range(case["forecast_start"], case["forecast_start"] + 20))
        base, _, _ = read_case(root, case_id, "SimpleRes")
        assert base["truth_source"].shape == (2, 20, 64, 128)
        np.testing.assert_array_equal(base["truth"], base["truth_source"][:, :, ::2, ::2])
        assert base["dipred"].shape == (2, 20, 32, 64) and np.any(base["corrector"])
        for name, spec in case["outputs"].items():
            meta = manifest["files"][spec["file"]]["arrays"][spec["key"]]
            assert meta == dict(shape=[2, 20, 32, 64], dtype="float32"), (case_id, name)
    for letter in POSITIONS:
        for name in (manifest["best_validation"][letter], manifest["matched_rho"]["runs"][letter]):
            assert manifest["runs"][name]["position"] == letter
        assert manifest["runs"][manifest["matched_rho"]["runs"][letter]]["rho_target"] == .12
    print(len(expected), len(manifest["cases"]), len(manifest["files"]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="command", required=True)
    write = cmd.add_parser("export")
    for name in ("run", "cache", "raw", "report"):
        write.add_argument(name, type=Path)
    check = cmd.add_parser("verify")
    check.add_argument("root", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        export(args.run, args.cache, args.raw, args.report)
    else:
        verify(args.root)


if __name__ == "__main__":
    main()
