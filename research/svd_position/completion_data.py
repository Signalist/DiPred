"""Read, index and verify ABCD figure data using only repository artifacts."""
import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path

import numpy as np

from .plot_data import LEADS, POSITIONS, read_manifest, verify as verify_prior
from .verify import digest

PLAN = json.loads(Path(__file__).with_name("completion_protocol.json").read_text())
ROOT = Path("reports/svd_position/final_plot_data")
FIELDS = ("dipred", "res", "corrector", "pred_final", "error_after", "truth")
CHANNELS = ("u", "v")
STEP_FIELDS = {
    "train_mse": "training_mse", "validation_mse": "validation_mse_pre_update",
    "raw_svd_loss": "svd_loss", "weighted_svd_loss": "weighted_svd_loss",
    "total_loss": "total_loss", "mse_grad_norm": "mse_grad_norm",
    "svd_grad_norm": "svd_grad_norm", "weighted_svd_grad_norm": "weighted_svd_grad_norm",
    "applied_svd_grad_norm": "weighted_applied_svd_grad_norm",
    "actual_grad_ratio": "actual_ratio", "gradient_cosine": "cosine",
}


def formal_id(objective, rho):
    return f"full.{PLAN['seed']}.{objective}.rho.{rho:g}"


def scan_groups(manifest):
    groups = defaultdict(list)
    for name, run in manifest["runs"].items():
        if run["position"] in POSITIONS and run["phase"] in ("screen", "extended"):
            group = run["position"], run["objective"], run["phase"], run["mode"], run["seed"]
            groups[group].append(name)
    return {group: sorted(names, key=lambda n: manifest["runs"][n]["lambda_value"])
            for group, names in sorted(groups.items())}


def table(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(path, rows, names=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix == ".gz":
        with path.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as archive:
            import io
            with io.TextIOWrapper(archive, encoding="utf-8", newline="") as out:
                writer = csv.DictWriter(out, fieldnames=names or list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
    else:
        with path.open("w", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=names or list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


class Data:
    def __init__(self, root):
        self.root = root
        self.prior_root = root.parent / "plot_data"
        self.prior = read_manifest(self.prior_root)
        self.manifest = read_manifest(root)
        self.runs = {**self.prior["runs"], **self.manifest["new_runs"]}
        self.trace_cache = {}

    def shared(self, case):
        with np.load(self.prior_root / self.prior["cases"][case]["shared"],
                     allow_pickle=False) as z:
            return {k: z[k] for k in ("truth", "dipred", "x", "y", "target_time", "frame_indices")}

    def observed(self, case):
        """Return measured history and truth on source grid plus the model grid."""
        context = self.prior["cases"][case]
        with np.load(self.prior_root / context["shared"], allow_pickle=False) as z:
            arrays = {key: z[key] for key in z.files if "__" not in key}
        with np.load(self.root / self.manifest["history"][case]["file"], allow_pickle=False) as z:
            arrays.update({key: z[key] for key in z.files})
        arrays["history"] = arrays["history_source"][:, :, ::2, ::2]
        return arrays, context

    def fields(self, case, name, shared=None):
        if shared is None:
            shared = self.shared(case)
        if name in self.prior["runs"]:
            info = self.prior["cases"][case]["outputs"][name]
            path = self.prior_root / info["file"]
        else:
            info = self.manifest["case_outputs"][case][name]
            path = self.root / info["file"]
        with np.load(path, allow_pickle=False) as z:
            correction = z[info["key"]]
        final = shared["dipred"] + correction
        return {**shared, "corrector": correction, "res": shared["truth"] - shared["dipred"],
                "pred_final": final, "error_after": shared["truth"] - final}

    def trace(self, name):
        run = self.runs[name]
        path = ((self.root if name in self.manifest["new_runs"] else self.prior_root)
                / run["training_trace"])
        if path not in self.trace_cache:
            by_id = defaultdict(list)
            for row in table(path):
                by_id[row["id"]].append(row)
            self.trace_cache[path] = by_id
        return self.trace_cache[path][name]

    def training(self, name):
        """Expose canonical columns while retaining the complete original row."""
        for raw in self.trace(name):
            values = {alias: float(raw[key]) if raw.get(key) else None
                      for alias, key in STEP_FIELDS.items()}
            pre_clip = float(raw["clip_before"])
            bound = float(raw.get("clip_after_bound") or raw["clip_after"])
            yield {**raw, **values, "step": int(raw["step"]),
                   "global_step": 300 + int(raw["step"]),
                   "layerwise_gradient_cosine": {
                       key.rsplit("/", 1)[0]: float(value) for key, value in raw.items()
                       if key.endswith("/cosine") and value},
                   "clip_before": pre_clip, "clip_after_bound": bound,
                   "clip_after": pre_clip * min(1., 1. / (pre_clip + 1e-6))}


def figure_coverage(prior):
    cases = sorted(prior["cases"])
    available = {(p, phase, mode) for p, _, phase, mode, _ in scan_groups(prior)}
    for figure in range(1,12):
        for letter in POSITIONS:
            for component in CHANNELS:
                for case in cases:
                    for phase, mode in (("full", "rho"), ("screen", "fixed"),
                                        ("screen", "rho"), ("extended", "rho")):
                        status = "NOT_APPLICABLE"
                        if phase == "full":
                            if figure in (1,2,3,4,5,8,9):
                                status = "AVAILABLE"
                            elif figure in (6,7,11):
                                status = "SHARED"
                        elif (letter, phase, mode) in available:
                            if figure in (2,3,4):
                                status = "AVAILABLE"
                            elif figure in (6,10):
                                status = "SHARED"
                        yield dict(figure=figure, position=letter, channel=component,
                                   case=case, phase=phase, mode=mode, status=status)


def index_components(root):
    manifest = read_manifest(root)
    rows = list(figure_coverage(read_manifest(root.parent / "plot_data")))
    write_table(root / "figure_coverage.csv", rows)
    for rel in ("figure_coverage.csv", "training/formal_component_mse.csv.gz",
                "training/formal_component_receipt.json"):
        path = root / rel
        manifest["files"][rel] = dict(bytes=path.stat().st_size, sha256=digest(path))
    temporary = root / "manifest.tmp"
    temporary.write_text(json.dumps(manifest, indent=2) + "\n")
    temporary.replace(root / "manifest.json")


def verify(root):
    verify_prior(root.parent / "plot_data")
    data = Data(root)
    m = data.manifest
    for relative, spec in {**m["files"], **m["references"]}.items():
        path = root / relative
        if (not path.exists() or path.stat().st_size != spec["bytes"]
                or digest(path) != spec["sha256"]):
            raise ValueError(f"Missing or changed artifact {path}")
        if (path.stat().st_size >= 40_000_000 or path.suffix in (".pt", ".pth", ".ckpt", ".safetensors")
                or (path.stat().st_size < 1024 and
                    path.read_bytes().startswith(b"version https://git-lfs.github.com/spec/v1"))):
            raise ValueError(f"Invalid release artifact {path}")
        if "arrays" in spec:
            with np.load(path, allow_pickle=False) as shard:
                if set(shard.files) != set(spec["arrays"]):
                    raise ValueError(f"Array names differ in {path}")
                for key, item in spec["arrays"].items():
                    arr = shard[key]
                    if list(arr.shape) != item["shape"] or str(arr.dtype) != item["dtype"] or not np.isfinite(arr).all():
                        raise ValueError(f"Invalid shape, dtype or value: {path}:{key}")
    assert set(m["representatives"]) == set(m["formal_scan"]) == set(POSITIONS)
    assert m["leads"] == LEADS and set(m["case_outputs"]) == set(data.prior["cases"])
    assert set(m["new_runs"]).isdisjoint(data.prior["runs"])
    original_registry = {r["id"]: r for r in table(root.parent / "statistics/registry.csv")}
    new_registry = {r["id"]: r for r in table(root / "formal/registry.csv")}
    protocol = json.loads((root / "formal/protocol_receipt.json").read_text())
    validation = json.loads((root / "validation/final.json").read_text())
    receipts = json.loads((root.parent / "statistics/receipts.json").read_text())
    score_receipt = json.loads((root / "formal/all_origin_receipt.json").read_text())
    assert score_receipt["inference_inputs"] == ["history[origin:origin+20]", "frozen_backbone_prediction"]
    assert score_receipt["evaluation_targets"] == "future[origin+20:origin+40]"
    assert protocol["launcher_sha256"] == digest(Path(__file__).with_name("complete_train.py"))
    assert protocol["completion_protocol_sha256"] == digest(Path(__file__).with_name("completion_protocol.json"))
    for filename, checksum in protocol["sources"].items():
        assert digest(Path(__file__).with_name(filename)) == checksum, filename
    warm_rows = table(root.parent / "statistics/training/warm-P0.csv.gz")
    assert [int(row["step"]) for row in warm_rows if row["id"] == "warm.42"] == list(range(1,301))
    assert all(protocol[key] == value for key, value in PLAN.items())
    cases = set(data.prior["cases"])
    assert set(new_registry) == set(m["new_runs"])
    for letter, spec in PLAN["positions"].items():
        required = [formal_id(spec["objective"], level) for level in spec["rho"]]
        assert m["formal_scan"][letter] == [PLAN["matched_control"], *required], letter
        for name in [PLAN["matched_control"], *required]:
            receipt = validation.get(name) or receipts[name]
            assert receipt["warm_sha256"] == protocol["warm_sha256"], name
            assert receipt["steps_written"] == PLAN["formal_updates"], name
            assert receipt["seed"] == PLAN["seed"], name
        best = m["representatives"][letter]
        assert data.runs[best]["position"] == letter and data.runs[best]["phase"] == "full", best
        assert m["matched_rho"][letter] == formal_id(spec["objective"], PLAN["shared_rho"])
        candidate = m["best_validation_seed42"][letter]
        assert data.runs[candidate]["position"] == letter and data.runs[candidate]["seed"] == 42, candidate
    for name, run in data.runs.items():
        if run["phase"] == "historical":
            continue
        row = (new_registry if name in new_registry else original_registry)[name]
        expected = (600 if run["phase"] == "full" else 12 if run["mode"] == "fixed" else 40)
        assert run["objective"] == row["arm"] and run["mode"] == row["mode"], name
        assert row["phase"] == run["phase"] and row["status"] == "ok", name
        assert int(row["seed"]) == run["seed"] and float(row["lambda_value"]) == run["lambda_value"], name
        assert int(row["position"]) == run["original_position"] and int(row["steps"]) == expected, name
        assert (float(row["rho"]) if row["rho"] else None) == run["rho_target"], name
        trace = data.trace(name)
        assert [int(t["step"]) for t in trace] == list(range(1, expected+1)), (name, run["training_trace"])
        for step in trace:
            assert step["status"] == "ok" and float(step["lambda"]) == run["lambda_value"], (name, step["step"])
            for canonical, native in STEP_FIELDS.items():
                if run["lambda_value"] == 0 and canonical not in ("train_mse", "validation_mse", "total_loss", "mse_grad_norm"):
                    continue
                assert np.isfinite(float(step[native])), (name, run["training_trace"], step["step"], native)
            if run["lambda_value"] > 0:
                assert any(k.endswith("/cosine") and v for k, v in step.items()), (name, step["step"])
        if name in new_registry:
            assert validation[name]["warm_sha256"] == protocol["warm_sha256"] and validation[name]["steps_written"] == expected
    for split, path in (("old", data.prior_root / "window_scores.csv.gz"),
                        ("new", root / "formal/window_scores.csv.gz")):
        scores = {(r["case"], r["run_id"], r["channel"], int(r["lead"])): float(r["mse"]) for r in table(path)}
        ids = set(m["new_runs"] if split == "new" else data.prior["runs"])
        assert len(scores) == len(cases)*len(ids)*40, path
        for case in sorted(cases):
            shared = data.shared(case)
            old_case = data.prior["cases"][case]
            assert set(m["case_outputs"][case]) == set(m["new_runs"])
            with np.load(root / m["history"][case]["file"], allow_pickle=False) as z:
                start = old_case["window_start"]
                np.testing.assert_array_equal(z["history_frame_indices"], np.arange(start, start+20))
                assert z["history_source"].shape == (2, 20, 64, 128)
                assert z["history_source"].dtype == np.float32
                assert z["history_time"][-1] < shared["target_time"][0]
            for name in ids:
                fields = data.fields(case, name, shared)
                assert fields["corrector"].shape == (2, 20, 32, 64), (case, name)
                assert fields["corrector"].dtype == np.float32, (case, name)
                np.testing.assert_array_equal(fields["pred_final"], fields["dipred"] + fields["corrector"], err_msg=f"{case}/{name}")
                np.testing.assert_array_equal(fields["error_after"], fields["truth"] - fields["pred_final"], err_msg=f"{case}/{name}")
                actual = np.square(fields["error_after"], dtype=np.float64).mean((-2, -1))
                expected = np.array([[scores[(case, name, ch, i)] for i in range(1,21)] for ch in CHANNELS])
                np.testing.assert_allclose(actual, expected, atol=2e-10, rtol=3e-6, err_msg=f"{path}: {case}/{name}")
    scores = table(root / "formal/test_by_track_lead_channel.csv.gz")
    tracks = {r["file"] for r in scores}
    assert len(tracks) == 12
    keys = {(r["file"], r["method"], r["channel"], int(r["lead"])) for r in scores}
    assert keys == {(t, n, c, i) for t in tracks for n in m["new_runs"] for c in CHANNELS for i in range(1,21)}
    component_rows = table(root / "training/formal_component_mse.csv.gz")
    component_receipt = json.loads((root / "training/formal_component_receipt.json").read_text())
    scan_ids = {name for names in m["formal_scan"].values() for name in names}
    assert set(component_receipt["runs"]) == scan_ids
    assert component_receipt["warm_sha256"] == protocol["warm_sha256"]
    assert component_receipt["replay_source_sha256"] == digest(Path(__file__).with_name("completion_components.py"))
    by_component = {}
    for r in component_rows:
        key = (r["id"], int(r["step"]), r["channel"])
        assert key not in by_component and int(r["global_step"]) == 300 + int(r["step"]), key
        by_component[key] = r
    assert set(by_component) == {(name, i, c) for name in scan_ids for i in range(1,601) for c in CHANNELS}
    for name in scan_ids:
        receipt = validation.get(name) or receipts[name]
        assert receipt["trace_sha256"] == component_receipt["runs"][name]["source_trace_sha256"], name
        for step in data.trace(name):
            i = int(step["step"])
            for field, raw in (("train_mse", "training_mse"), ("validation_mse", "validation_mse_pre_update")):
                actual = np.mean([float(by_component[name,i,c][field]) for c in CHANNELS])
                joint = float(by_component[name,i,"u"][field+"_joint"])
                assert joint == float(by_component[name,i,"v"][field+"_joint"])
                np.testing.assert_allclose(actual, joint, rtol=4e-6, err_msg=f"{name}:{i}:{field}")
                if component_receipt["runs"][name]["trace_matches_reference"]:
                    np.testing.assert_allclose(joint, float(step[raw]), rtol=3e-5, atol=1e-9,
                                               err_msg=f"{name}:{i}:{field}:original")
    figure_rows = table(root / "figure_coverage.csv")
    expected_figures = [{k:str(v) for k,v in row.items()} for row in figure_coverage(data.prior)]
    assert figure_rows == expected_figures
    matrix = table(root / "coverage_matrix.csv.gz")
    expected_count = len(data.runs) * len(cases) * len(FIELDS) * len(CHANNELS) * 20
    assert len(matrix) == expected_count
    assert len({(r["run_id"], r["case"], r["field"], r["channel"], r["lead"]) for r in matrix}) == expected_count
    assert {r["status"] for r in matrix} == {"AVAILABLE"}
    print(f"Verified {len(data.runs)} runs, {len(cases)} common cases, {len(scores)} new test rows, ABCD 4×4 formal scan.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["verify", "index-components"])
    parser.add_argument("root", nargs="?", default=ROOT, type=Path)
    args = parser.parse_args()
    if args.command == "index-components":
        index_components(args.root)
    else:
        verify(args.root)


if __name__ == "__main__":
    main()
