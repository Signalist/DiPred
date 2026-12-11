"""Export and validate the eight-file SVD plotting dataset without rendering."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import subprocess

import numpy as np

from .completion_data import Data, PLAN, table, write_table
from .field_text import LIMIT, read_field, write_fields
from .minimal_runs import OBJECTIVES, TARGETS, missing_targets
from .plot_data import LEADS, POSITIONS, read_manifest
from .verify import digest

REPORT = Path("reports/svd_position")
ROOT = REPORT / "plot_minimal"
CASE = "typical"
BASELINE = "SimpleRes"
NATIVE = "DiPred"
SEED = PLAN["seed"]
STEPS = PLAN["formal_updates"]
WARMUP = PLAN["warmup"]
FLOW_LEADS = np.asarray(LEADS, dtype=np.int32)
FLOW_INDICES = FLOW_LEADS - 1
CONFIG_COLUMNS = ("config_id", "position", "objective", "lambda", "seed", "array_index",
                  "validation_mse", "test_mse_v", "is_best", "is_baseline", "status")
SWEEP_COLUMNS = ("config_id", "position", "lambda", "seed", "validation_mse", "test_mse_v", "status")
TRAIN_COLUMNS = ("config_id", "global_step", "train_mse", "validation_mse",
                 "svd_loss", "weighted_svd_loss", "total_loss")
LEAD_COLUMNS = ("lead", "dipred", "simpleres", "A_best", "B_best", "C_best", "D_best")
FILES = {"shared.npz", "correctors.npz", "configs.csv", "mse_by_lead.csv",
         "correction_rate.csv", "lambda_sweep.csv", "manifest.json", "README.md"}


def correction_rates(mse):
    return [{"lead": row["lead"], **{key: 100 * (1 - float(row[key])/float(row["dipred"]))
                                   for key in LEAD_COLUMNS[2:]}} for row in mse]


def write_training(root, rows, configs):
    by_config = defaultdict(list)
    for row in rows:
        by_config[row["config_id"]].append(row)
    paths = {}
    for config in configs:
        name = config["config_id"]
        if config["array_index"] not in ("", None) and name in by_config:
            prefix = f"statistics/{config['position']}/lambda_{config['lambda']}/{name}"
            paths[name] = f"{prefix}/training_loss.csv"
    for seed in sorted({row["seed"] for row in configs if row["config_id"] in paths}):
        name = f"warm.{seed}"
        paths[name] = f"statistics/shared/{name}/training_loss.csv"
    for name, path in paths.items():
        write_table(root/path, by_config[name], TRAIN_COLUMNS)
    return paths


def read_training(root, manifest):
    for config_id, path in manifest["training"]["paths"].items():
        for row in table(root/path):
            if row["config_id"] != config_id:
                raise ValueError(f"Training config does not match manifest: {path}")
            yield row


def plotting_arrays(root, manifest, configs):
    index = manifest["field_index"]
    plotted = sorted((r for r in configs if r["array_index"] is not None), key=lambda r:r["array_index"])
    shared_ids = index.keys() - {r["config_id"] for r in plotted}
    shared = {name: read_field(root,index[name]) for name in shared_ids}
    correctors = np.stack([read_field(root,index[r["config_id"]]) for r in plotted])
    return shared, correctors


def index_files(root):
    return {path: {"bytes": (root/path).stat().st_size, "sha256": digest(root/path)}
            for path in sorted(FILES - {"manifest.json"})}


def write_manifest(root, manifest, configs, warmups, training_paths):
    by_id = {row["config_id"]: row for row in configs}
    manifest.update(
        coordinates={"axes": ["row", "column"], "x": "increases with column",
                     "y": "decreases with row", "grid": "fields/shared/x and fields/shared/y",
                     "array_order": ["lead", "row", "column"],
                     "chunk_rows": "zero-based, start inclusive, stop exclusive"},
        normalization={"spatial_fields": "physical PIV scale; no normalization",
                       "training_loss": "original optimization objectives, as logged",
                       "evaluation": "physical velocity squared"},
        training={"paths": training_paths,
                  "warmup_by_seed": {seed:name for seed,name in warmups.items() if name in training_paths},
                  "steps_after_warmup": STEPS,
                  "validation_timing": "before update; unmeasured values empty",
                  "columns": list(TRAIN_COLUMNS)},
        figures={
            "Fig1": ["dipred_v", "residual_v", "corrector_v", "prediction_v", "error_after_v", "truth_v"],
            "Fig2": "corrector_v by position and lambda",
            "Fig3": "prediction_v by position and lambda",
            "Fig4": "error_after_v by position and lambda",
            "Fig5": "cross-position comparison using selected validation configurations",
            "statistics": ["training", "mse_by_lead.csv", "correction_rate.csv", "lambda_sweep.csv"]},
        derived_fields={"residual_v": "truth_v - dipred_v",
                        "prediction_v": "dipred_v + corrector_v",
                        "error_after_v": "residual_v - corrector_v"},
        best_lambda={p:by_id[name]["lambda"] for p,name in manifest["best_selection_rule"]["selected"].items()},
        experiment_parameters={row["config_id"]: {
            key: row[key] for key in ("position", "lambda", "objective", "seed", "array_index")}
            for row in configs if row["array_index"] not in ("", None)},
        binary_arrays={
            "shared.npz": {name: {k: manifest["field_index"][name][k] for k in ("dtype","shape")}
                           for name in manifest["field_index"] if name not in by_id},
            "correctors.npz": {"corrector_v": {"dtype": "float32",
                                                "shape": [sum(r["array_index"] not in ("",None) for r in configs),
                                                          *manifest["field_shape"]]}}})
    document = json.dumps(manifest, ensure_ascii=False, separators=(",",":")) + "\n"
    if len(document.encode("utf-8")) > LIMIT:
        raise ValueError("Manifest exceeds JSON size limit")
    (root/"manifest.json").write_text(document, encoding="utf-8")


def color_limits(truth, base, corrections):
    finals = base + corrections
    residual = truth - base
    remainder = residual - corrections
    lower = min(truth.min(), base.min(), finals.min())
    upper = max(truth.max(), base.max(), finals.max())
    bound = max(np.abs(residual).max(), np.abs(corrections).max(), np.abs(remainder).max())
    return dict(velocity=[float(lower), float(upper)], residual=[-float(bound), float(bound)])


def ranks(configs):
    return {position: min((r for r in configs if r["position"] == position and r["seed"] == SEED
                           and r["status"] == "ok" and not r["objective"].endswith("+projected")),
                          key=lambda r: (r["validation_mse"], r["config_id"]))["config_id"]
            for position in POSITIONS}


def scan(configs, position):
    values = [r for r in configs if r["position"] == position and r["seed"] == SEED
              and r["objective"] == OBJECTIVES[position] and r["status"] == "ok"]
    ids = {}
    for row in sorted(values, key=lambda r: (".fixed." not in r["config_id"], r["config_id"])):
        ids.setdefault(row["lambda"], row["config_id"])
    return [ids[weight] for weight in sorted(ids)]


def source_runs(report, run):
    raw = {}
    prior = report / "statistics"
    followup = report / "final_plot_data" / "formal"
    for path in (prior, followup):
        for row in table(path/"registry.csv"):
            if row["phase"] != "full" or int(row["position"]) not in range(1,5) or row["loss"] == "time":
                continue
            name = row["id"]
            raw[name] = dict(row, path=path / row["trace_file"])
            if path == followup:
                raw[name]["path"] = (path.parent / row["trace_file"])
    for path in sorted((run/"receipts").glob("*.json")):
        item = json.loads(path.read_text())
        name = item["id"]
        steps = item["steps_written"]
        status = item["status"] if item["status"] != "ok" or steps == STEPS else "incomplete"
        trace = run/"traces"/f"{name}.csv.gz"
        if digest(trace) != item["trace_sha256"]:
            raise ValueError(f"Trace provenance mismatch: {name}")
        raw[name] = dict(id=name, seed=item["seed"], arm=item["arm"], mode=item["mode"],
                         position=next(p for p, pair in POSITIONS.items() if pair[0] == int(item["arm"][1])),
                         lambda_value=item["lambda"], status=status, validation_mse=item["validation_mse"],
                         steps=steps, path=trace)
    return raw


def old_scores(report):
    sources = (report/"statistics/test_by_track_lead_channel.csv.gz",
               report/"final_plot_data/formal/test_by_track_lead_channel.csv.gz")
    sums = defaultdict(lambda: np.zeros(20, dtype=np.float64))
    counts = defaultdict(int)
    complete_tracks = defaultdict(set)
    for path in sources:
        for row in table(path):
            if row["channel"] != "v":
                continue
            seed = int(row["seed"])
            name = row["method"]
            if name == "Native":
                name = NATIVE
            elif name == BASELINE and seed == SEED:
                pass
            else:
                name = name if name.startswith("full.") else f"full.{seed}.{name}"
            track = row["file"]
            lead = int(row["lead"])
            amount = int(row["origins"])
            if (track, lead) in complete_tracks[name]:
                raise ValueError(f"Duplicate test result: {name}/{track}/{lead}")
            complete_tracks[name].add((track, lead))
            sums[name][lead-1] += float(row["mse"]) * amount
            if lead == 1:
                counts[name] += amount
    native_tracks = complete_tracks[NATIVE]
    if len(native_tracks) != 12*20 or counts[NATIVE] != 12*829:
        raise ValueError("Frozen test cohort changed")
    for name, tracks in complete_tracks.items():
        if tracks != native_tracks or counts[name] != counts[NATIVE]:
            raise ValueError(f"Test coverage mismatch: {name}")
    return {name: v/counts[name] for name,v in sums.items()}


def score_new(run, cache, raw, report):
    """Keep only lead aggregates and a single five-frame correction per model."""
    import torch
    from research.structured_residual.core import SOURCE_PROTOCOL, configure
    from .evaluate import read_source
    from .model import load_position
    from .train import known

    configure()
    models = {}
    for path in sorted((run/"receipts").glob("*.json")):
        item = json.loads(path.read_text())
        name = item["id"]
        if item["status"] == "ok" and item["steps_written"] == STEPS:
            if not known(run, name):
                raise ValueError(f"Unverified checkpoint {name}")
            models[name] = load_position(run/"weights"/f"{name}.pt", "cuda")
    if not models:
        return {}, {}
    records = json.loads(SOURCE_PROTOCOL.read_text())["records"]["test"]
    case = read_manifest(report/"plot_data")["cases"][CASE]
    scores = {name: np.zeros(20,dtype=np.float64) for name in [NATIVE,*models]}
    corrections = {}
    count = 0
    torch_offsets = torch.arange(20)
    torch_leads = torch.tensor(FLOW_INDICES, dtype=torch.long, device="cuda")
    with torch.inference_mode():
        for record in records:
            origins, bases, fields = read_source(record, cache, raw)
            for ids, base in zip(origins.split(32), bases.split(32)):
                history = fields[:, ids[:,None]+torch_offsets].transpose(0,1).contiguous().cuda()
                base = base.cuda()
                predictions = {name: model(history,base)[:,1] for name,model in models.items()}
                labels = fields[1,ids[:,None]+torch_offsets+20].contiguous().cuda()
                scores[NATIVE] += (base[:,1]-labels).square().mean((-2,-1)).sum(0,dtype=torch.float64).cpu().numpy()
                for name, delta in predictions.items():
                    err = (base[:,1]+delta-labels).square().mean((-2,-1))
                    scores[name] += err.sum(0,dtype=torch.float64).cpu().numpy()
                count += len(ids)
                if record["file"] == case["trajectory_id"] and int(ids[0]) <= case["window_start"] <= int(ids[-1]):
                    case_index = case["window_start"] - int(ids[0])
                    corrections = {name: v[case_index].index_select(0,torch_leads).cpu().numpy()
                                   for name,v in predictions.items()}
            print("scored", record["file"], len(origins), len(models), flush=True)
    if count != 12*829 or set(corrections) != set(models):
        raise ValueError("Unexpected historical test coverage or typical case")
    for values in scores.values():
        values /= count
    return scores, corrections


def trace_rows(configs, sources, report):
    by_path = {}
    traces = {}
    seeds = {r["seed"] for r in configs if r["config_id"] != BASELINE and r["config_id"] in sources}
    warmups = {str(seed): f"warm.{seed}" for seed in sorted(seeds)}
    warm_path = report/"statistics/training/warm-P0.csv.gz"
    for path in {item["path"] for item in sources.values()} | {warm_path}:
        by_path[path] = defaultdict(list)
        for row in table(path):
            by_path[path][row["id"]].append(row)

    def steps(name, original, offset, count, weight):
        if len(original) != count or [int(r["step"]) for r in original] != list(range(1,count+1)):
            raise ValueError(f"Unexpected training steps in {name}")
        for row in original:
            if row.get("lambda") and float(row["lambda"]) != weight:
                raise ValueError(f"Training λ mismatch for {name} step {row['step']}")
            yield dict(config_id=name, global_step=int(row["step"])+offset,
                       train_mse=row["training_mse"], validation_mse=row.get("validation_mse_pre_update"),
                       svd_loss=row.get("svd_loss"), weighted_svd_loss=row.get("weighted_svd_loss"),
                       total_loss=row["total_loss"])
    for name in warmups.values():
        traces[name] = list(steps(name,by_path[warm_path][name],0,WARMUP,0.))
    for cfg in configs:
        name = cfg["config_id"]
        if name in sources:
            source = sources[name]
            traces[name] = list(steps(name,by_path[source["path"]][name],WARMUP,int(source["steps"]),cfg["lambda"]))
    return warmups, [row for part in traces.values() for row in part]


def config_rows(sources, lookup):
    configs = []
    for name,row in sources.items():
        position = str(row["position"])
        if position.isdigit():
            position = next(p for p,value in POSITIONS.items() if value[0] == int(position))
        objective = row["arm"] + ("+projected" if row["mode"] == "projected" else "")
        validation = float(row["validation_mse"])
        status = str(row["status"])
        if status == "ok" and (int(row["steps"]) != STEPS or not np.isfinite(validation) or name not in lookup):
            raise ValueError(f"Unverified completed run: {name}")
        configs.append(dict(config_id=name, position=position, objective=objective,
                            **{"lambda": float(row["lambda_value"])}, seed=int(row["seed"]), array_index=None,
                            validation_mse=validation if status == "ok" else None,
                            test_mse_v=float(lookup[name].mean()) if status == "ok" else None,
                            is_best=0, is_baseline=0, status=status))
    for position in POSITIONS:
        for value in TARGETS:
            if not any(r["position"] == position and r["objective"] == OBJECTIVES[position]
                       and r["lambda"] == value and r["seed"] == SEED for r in configs):
                name = f"full.{SEED}.{OBJECTIVES[position]}.fixed.{value:g}"
                configs.append(dict(config_id=name, position=position, objective=OBJECTIVES[position],
                                    **{"lambda": value}, seed=SEED, array_index=None, validation_mse=None,
                                    test_mse_v=None, is_best=0, is_baseline=0, status="not_run"))
    configs.sort(key=lambda r: (r["position"],r["seed"]!=SEED,r["objective"],r["lambda"],r["seed"],r["config_id"]))
    start = dict(config_id=BASELINE, position=BASELINE, objective="MSE", **{"lambda": 0.},
                 seed=SEED, array_index=None, validation_mse=None, test_mse_v=float(lookup[BASELINE].mean()),
                 is_best=0, is_baseline=1, status="ok")
    return [start,*configs]


def export(report, output, run, cache, raw):
    base_sha = subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip()
    original = Data(report/"final_plot_data")
    prototype = original.prior["cases"][CASE]
    scores = old_scores(report)
    new_scores, new_fields = score_new(run, cache, raw, report)
    if new_scores:
        np.testing.assert_allclose(new_scores.pop(NATIVE), scores[NATIVE], rtol=3e-6, atol=0.)
    if set(scores) & set(new_scores):
        raise ValueError("Existing and new scores overlap")
    scores.update(new_scores)
    sources = source_runs(report,run)
    configs = config_rows(sources,scores)
    best = ranks(configs)
    arrays = [BASELINE]
    for position in POSITIONS:
        arrays.extend(scan(configs, position))
        if best[position] not in arrays:
            arrays.append(best[position])
    indices = {name:i for i,name in enumerate(arrays)}
    for row in configs:
        name = row["config_id"]
        row["array_index"] = indices.get(name)
        row["is_best"] = int(name in best.values())
    shared = original.shared(CASE)
    with np.load(original.prior_root/prototype["shared"],allow_pickle=False) as z:
        measured = z["measurement_valid"][FLOW_INDICES]
        for key in prototype["source_mask_keys"]:
            if key not in z.files:
                raise ValueError(f"Missing genuine recorded mask {key}")
        masks = {key:z[key] for key in prototype["source_mask_keys"]}
    shared_arrays = dict(truth_v=shared["truth"][1,FLOW_INDICES],
                         dipred_v=shared["dipred"][1,FLOW_INDICES], lead=FLOW_LEADS,
                         x=shared["x"].astype(np.float32),y=shared["y"].astype(np.float32),
                         measurement_valid=measured, **masks)
    correction = np.stack([new_fields[name] if name in new_fields
                           else original.fields(CASE,name,shared)["corrector"][1,FLOW_INDICES] for name in arrays])
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output/"shared.npz", **shared_arrays)
    np.savez_compressed(output/"correctors.npz", corrector_v=correction)
    warmups, rows = trace_rows(configs,sources,report)
    write_table(output/"configs.csv",configs,CONFIG_COLUMNS)
    training_paths = write_training(output,rows,configs)
    score_columns = [NATIVE,BASELINE,*(best[p] for p in POSITIONS)]
    values = [dict(zip(LEAD_COLUMNS,[i+1,*(scores[n][i] for n in score_columns)])) for i in range(20)]
    write_table(output/"mse_by_lead.csv",values,LEAD_COLUMNS)
    write_table(output/"correction_rate.csv",correction_rates(values))
    sweep = [dict(config_id=NATIVE,position=NATIVE,seed=0,validation_mse=None,
                  test_mse_v=float(scores[NATIVE].mean()),status="ok",**{"lambda":None})]
    sweep += [{key:row[key] for key in SWEEP_COLUMNS} for row in configs]
    write_table(output/"lambda_sweep.csv",sweep,SWEEP_COLUMNS)
    field_index = write_fields(output, shared_arrays, correction, configs)
    files = index_files(output)
    files["lambda_sweep.csv"].update(target_lambda=TARGETS, seed_for_main_scan=SEED,
                                    initially_missing=missing_targets(report),completed_new_runs=len(new_fields),
                                    test_reference_only=[NATIVE,BASELINE])
    manifest = dict(source_commit=base_sha,
                    position_definitions={p:dict(code=f"P{tag}", meaning=definition, scan_objective=OBJECTIVES[p])
                                          for p,(tag,definition) in POSITIONS.items()},
                    trajectory_id=prototype["trajectory_id"], window_start=prototype["window_start"],
                    sample_selection_rule=original.prior["sample_rule"]+" Retain only its previously frozen typical window.",
                    lead_indices=LEADS, channel="v", field_shape=list(correction.shape[1:]), dtype="float32",
                    physical_unit="native PIV velocity; HDF5 source does not document a unit symbol",
                    physical_scale="source physical values on the 32×64 model evaluation grid; no rescaling",
                    color_limits=color_limits(shared_arrays["truth_v"],shared_arrays["dipred_v"],correction),
                    warmup_end_step=WARMUP,
                    best_selection_rule=dict(metric="final physical validation MSE (joint u/v), after step 600",
                                             seed=SEED, tie_break="config_id",
                                             eligibility="completed original and new SVD runs with ordinary optimizer updates; controls and projected-gradient variants excluded",
                                             selected=best),
                    mse_definition=dict(channel="v", unit="physical velocity squared", tracks=12, origins_per_track=829,
                                        aggregation="mean squared spatial error, pooled over all legal origins at the indicated lead",
                                        test_mse_v="arithmetic mean of the 20 test lead values"),
                    files=files, field_index=field_index, missing_configs=[r for r in configs if r["status"]!="ok"
                                                  and r["seed"]==SEED and r["objective"]==OBJECTIVES.get(r["position"])
                                                  and r["lambda"] in TARGETS])
    write_manifest(output, manifest, configs, warmups, training_paths)
    verify(output)


def read_configs(path):
    out = table(path)
    for row in out:
        for key in ("seed","is_best","is_baseline","array_index"):
            row[key] = int(row[key]) if row[key] else None
        for key in ("lambda","validation_mse","test_mse_v"):
            row[key] = float(row[key]) if row[key] else None
    return out


def figure_inputs(root):
    """Return arrays and raw series for the 24 panels in the requested order."""
    configs = read_configs(root/"configs.csv")
    by_id = {r["config_id"]:r for r in configs}
    chosen = ranks(configs)
    manifest = read_manifest(root)
    shared, correctors = plotting_arrays(root,manifest,configs)
    truth, base = shared["truth_v"], shared["dipred_v"]
    res = truth - base

    def data_for(name, kind):
        correction = correctors[by_id[name]["array_index"]]
        return {"corrector": correction, "pred_final": base + correction,
                "error_after": res - correction}[kind]

    yield_order = {}
    kinds = ("corrector","pred_final","error_after")
    main_scans = {p:scan(configs,p) for p in POSITIONS}
    for p,names in main_scans.items():
        name = chosen[p]
        yield_order[p+"-1"] = [base, res, *(data_for(name,k) for k in kinds), truth]
        for i,k in enumerate(kinds,2):
            yield_order[f"{p}-{i}"] = {n:data_for(n,k) for n in [BASELINE,*names]}
    for i,k in enumerate(kinds,1):
        yield_order[f"E-{i}"] = {p:data_for(n,k) for p,n in chosen.items()}
    selected = {BASELINE, *(n for names in main_scans.values() for n in names)}
    warm = manifest["training"]["warmup_by_seed"][str(SEED)]
    series = defaultdict(list)
    for row in read_training(root,manifest):
        series[row["config_id"]].append(row)
    yield_order["F-1"] = {n:series[n] for n in [warm,*sorted(selected-{BASELINE})]}
    mse = table(root/"mse_by_lead.csv")
    curves = {col:np.array([float(row[col]) for row in mse]) for col in LEAD_COLUMNS[1:]}
    yield_order["F-2"] = curves
    rates = table(root/"correction_rate.csv")
    yield_order["F-3"] = {col:np.array([float(row[col]) for row in rates]) for col in LEAD_COLUMNS[2:]}
    sweep = {r["config_id"]:r for r in table(root/"lambda_sweep.csv")}
    yield_order["F-4"] = {p:[sweep[n] for n in [BASELINE,*names]] for p,names in main_scans.items()}
    yield_order["F-5"] = {p:[r for r in rows if float(r["lambda"]) in TARGETS]
                          for p,rows in yield_order["F-4"].items()}
    return yield_order


def verify(root):
    manifest = read_manifest(root)
    files = manifest["files"]
    field_paths = {chunk[0] for spec in manifest["field_index"].values()
                   for chunks in spec["planes"].values() for chunk in chunks}
    paths = FILES | field_paths | set(manifest["training"]["paths"].values())
    assert paths == {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    assert set(files) == FILES-{"manifest.json"}
    assert (root/"manifest.json").stat().st_size <= LIMIT
    for name, spec in files.items():
        path = root/name
        if path.stat().st_size != spec["bytes"] or digest(path) != spec["sha256"]:
            raise ValueError(f"File checksum or length changed: {path}")
    assert manifest["channel"] == "v" and manifest["lead_indices"] == LEADS
    assert manifest["field_shape"] == [5,32,64] and manifest["dtype"] == "float32"
    for position,(tag,definition) in POSITIONS.items():
        assert manifest["position_definitions"][position] == dict(
            code=f"P{tag}",meaning=definition,scan_objective=OBJECTIVES[position]), position
    configs = read_configs(root/"configs.csv")
    shared, corrections = plotting_arrays(root,manifest,configs)
    with np.load(root/"shared.npz",allow_pickle=False) as original:
        for key, values in shared.items():
            assert values.shape == original[key].shape and values.dtype == original[key].dtype, key
            assert values.tobytes() == original[key].tobytes(), key
    with np.load(root/"correctors.npz",allow_pickle=False) as original:
        assert corrections.shape == original["corrector_v"].shape and corrections.dtype == original["corrector_v"].dtype
        assert corrections.tobytes() == original["corrector_v"].tobytes(), "corrector_v"
    truth, base = shared["truth_v"], shared["dipred_v"]
    np.testing.assert_array_equal(shared["lead"], FLOW_LEADS)
    assert all((root/path).stat().st_size <= LIMIT for path in field_paths)
    for field in (truth,base,*corrections):
        assert list(field.shape) == manifest["field_shape"] and field.dtype == np.float32
        assert np.isfinite(field).all()
    assert color_limits(truth,base,corrections) == manifest["color_limits"]
    indexed = {row["config_id"]:row for row in configs}
    assert len(indexed) == len(configs)
    assert indexed[BASELINE]["array_index"] == 0 and indexed[BASELINE]["lambda"] == 0
    assert {row["config_id"] for row in configs if row["is_baseline"]} == {BASELINE}
    assert np.any(corrections[0]), BASELINE
    expected_best = ranks(configs)
    assert manifest["best_selection_rule"]["selected"] == expected_best
    assert {r["config_id"] for r in configs if r["is_best"]} == set(expected_best.values())
    fields_needed = {BASELINE,*expected_best.values(),*(n for p in POSITIONS for n in scan(configs,p))}
    assert {r["config_id"] for r in configs if r["array_index"] is not None} == fields_needed
    assert sorted(r["array_index"] for r in configs if r["array_index"] is not None) == list(range(len(corrections)))
    sweep = table(root/"lambda_sweep.csv")
    sweep_ids = {r["config_id"]:r for r in sweep}
    assert len(sweep) == len(sweep_ids) and set(sweep_ids) == set(indexed)|{NATIVE}
    for row in table(root/"configs.csv"):
        assert {k:row[k] for k in SWEEP_COLUMNS} == sweep_ids[row["config_id"]], row["config_id"]
    missing = []
    for position in POSITIONS:
        for value in TARGETS:
            rows = [r for r in configs if r["position"]==position and r["objective"]==OBJECTIVES[position]
                    and r["lambda"]==value and r["seed"]==SEED]
            assert rows, (position,value)
            missing.extend(r for r in rows if r["status"]!="ok")
    assert {r["config_id"] for r in missing} == {r["config_id"] for r in manifest["missing_configs"]}
    indexed_training = defaultdict(list)
    warmup_ids = set(manifest["training"]["warmup_by_seed"].values())
    for row in read_training(root,manifest):
        assert tuple(row) == TRAIN_COLUMNS
        name = row["config_id"]
        indexed_training[name].append(int(row["global_step"]))
        if row["svd_loss"]:
            weight = indexed[name]["lambda"]
            np.testing.assert_allclose(float(row["weighted_svd_loss"]),weight*float(row["svd_loss"]),
                                       rtol=2e-7,atol=0.,err_msg=f"{name} step {row['global_step']}")
            np.testing.assert_allclose(float(row["total_loss"]),
                                       float(row["train_mse"])+float(row["weighted_svd_loss"]),
                                       rtol=2e-7,atol=0.,err_msg=f"{name} step {row['global_step']}")
        elif name in warmup_ids:
            assert row["total_loss"] == row["train_mse"] and row["weighted_svd_loss"] == ""
        else:
            assert indexed[name]["status"] != "ok", name
    for row in configs:
        name = row["config_id"]
        if name in fields_needed and name != BASELINE and row["status"] == "ok":
            assert indexed_training[name] == list(range(WARMUP+1,WARMUP+STEPS+1)), name
        elif name in indexed_training:
            steps = indexed_training[name]
            assert steps == list(range(WARMUP+1,WARMUP+len(steps)+1)), name
    for name in warmup_ids:
        assert indexed_training[name] == list(range(1,WARMUP+1)), name
    mse = table(root/"mse_by_lead.csv")
    assert [int(r["lead"]) for r in mse] == list(range(1,21))
    assert tuple(mse[0]) == LEAD_COLUMNS
    assert table(root/"correction_rate.csv") == [{k:str(v) for k,v in row.items()} for row in correction_rates(mse)]
    for column,name in zip(LEAD_COLUMNS[1:],[NATIVE,BASELINE,*expected_best.values()]):
        values = [float(r[column]) for r in mse]
        assert np.isfinite(values).all() and min(values)>0., name
        np.testing.assert_allclose(np.mean(values),float(sweep_ids[name]["test_mse_v"]),rtol=1e-14,err_msg=name)
    panels = figure_inputs(root)
    assert list(panels) == [*(f"{p}-{i}" for p in POSITIONS for i in range(1,5)),
                            *(f"E-{i}" for i in range(1,4)),*(f"F-{i}" for i in range(1,6))]
    for key, panel in panels.items():
        if key.split("-")[0] in {*POSITIONS,"E"}:
            fields = panel.values() if isinstance(panel,dict) else panel
            for field in fields:
                assert field.dtype == np.float32 and list(field.shape) == manifest["field_shape"], key
                assert np.isfinite(field).all(), key
    for position in POSITIONS:
        absent = {r["lambda"] for r in missing if r["position"]==position}
        found = {float(r["lambda"]) for r in panels["F-5"][position]}
        assert found == set(TARGETS)-absent, position
    print(f"Verified {len(panels)} figure inputs, {len(configs)} configurations, "
          f"{len(corrections)} unique correction slices, {len(missing)} missing targets.")
    print("Best by validation:", {p:indexed[n]["lambda"] for p,n in expected_best.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cli = parser.add_subparsers(dest="command", required=True)
    check = cli.add_parser("verify")
    check.add_argument("--root",type=Path,default=ROOT)
    write = cli.add_parser("export")
    write.add_argument("run",type=Path)
    write.add_argument("cache",type=Path)
    write.add_argument("raw",type=Path)
    write.add_argument("--report",type=Path,default=REPORT)
    write.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    if args.command == "verify":
        verify(args.root)
    else:
        export(args.report,args.root,args.run,args.cache,args.raw)


if __name__ == "__main__":
    main()
