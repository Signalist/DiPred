"""Freeze metadata, issue all forecasts, then project the corresponding targets."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
from torch.nn import functional as F

from cadence_data import lock as cadence_lock
from episode_data import Support
from fit_material import base_key, inputs, model_from, output, set_device
from flow import configure
from history_basis import native_defaults
from kinematics_data import digest
from material import ARMS
from projected_phase import short_issues
from reserve import ARCH
from revision_data import REFS, ReferenceIssue
from revision_refs import compare_simple
from state_data import CHECKPOINT
from utility_scope.cohorts.reserve_panel import canon, metarows

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
REGISTRY = BASE.parent / "cohorts/realpde_remaining_reservation.json"
CACHE = Path(os.environ.get("DIPRED_CONTROLLED_TRANSFER_CACHE", "/tmp/dipred-controlled-transfer-v1"))
SEEDS = (42, 7, 109)
STEP = "720"
DOMAIN = "numerical_controlled_cylinder"


def writes(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n")


def fingerprint(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def selections():
    registration = json.loads(REGISTRY.read_text())
    metadata = metarows("controlled_cylinder", "numerical")
    indexed = []
    for panel, known in registration["panels"].items():
        for case in known:
            if case["domain"] != DOMAIN:
                continue
            location = metadata[canon(case["file"])]
            assert (case["file"], case["dims"], case["group"]) == (
                location["file"], location["dims"], location["group"])
            assert not case["old_corrector"] and case["status"] == "adjacent_fit_pool"
            assert np.isclose(case["dt"], location["dt"], atol=2e-5)
            count = location["available_frames"]
            ends = [38, 2 * ((count - 41) // 2)]
            assert ends[1] - ends[0] >= 80 and location["regular"]
            indexed.append(dict(location, panel=panel, prior_adjacent_training=case["other_training"],
                                ends=ends, published_registration_origins=case["origins"]))
    assert len(indexed) == len({r["file"] for r in indexed}) == len({r["group"] for r in indexed}) == 9
    return indexed


def weight_identity():
    records = {}
    for seed in SEEDS:
        root = BASE / "replication" / str(seed)
        receipt = json.loads((root / "receipt.json").read_text())
        assert receipt["done"] and receipt["model"] == digest(BASE / "material.py")
        records[str(seed)] = {}
        for arm in ARMS:
            path = root / f"{arm}_{STEP}.pt"
            sha = digest(path)
            assert sha == receipt["training"][arm]["weights"][STEP]
            records[str(seed)][arm] = dict(path=str(path.relative_to(BASE)), sha256=sha)
        records[str(seed)]["source_receipt"] = digest(root / "receipt.json")
    return records


def lock():
    path = HERE / "freeze.json"
    frozen = json.loads(path.read_text()) if path.exists() else None
    source = selections() if frozen is None else frozen["source_data"]
    assert len(source) == 9
    record = dict(
        registry_sha256=digest(REGISTRY), source_data=source, source_models=weight_identity(),
        native_checkpoint=digest(CHECKPOINT), baselines=cadence_lock("sim_validation"),
        method={n: digest(HERE / n) for n in ("acquire.py", "analyse.py", "PROTOCOL.md")},
        architecture=digest(BASE / "material.py"), references=list(REFS),
        fit_code=digest(BASE / "fit_material.py"), velocity_read_during_registration=False,
        no_independent_confirmation=True, observed_and_forecast_frames=[20, 20],
        rates=[1, 2], native_denoising_steps=[99, 66, 33, 0],
    )
    if frozen is not None:
        assert frozen == record, "frozen metadata or weight identity changed"
    else:
        writes(path, record)
    print("Locked", len(record["source_data"]), "metadata-only files and", len(SEEDS)*len(ARMS), "heads.", flush=True)
    return record


def take_source(record, kind):
    assert kind in ("observed", "target")
    path = ARCH / record["geometry"] / "hf_dataset" / record["modality"] / record["shard"]
    offsets = np.arange(-19, 1) if kind == "observed" else np.arange(1, 21)
    selection = [(bound, rate) for bound in record["ends"] for rate in (1, 2)]
    index = np.stack([bound + rate * offsets for bound, rate in selection])
    with pa.memory_map(str(path)) as source:
        schema = pa.ipc.open_stream(source).schema
        included = [schema.get_field_index(n) for n in ("sim_id", "u", "v", "t")]
        assert min(included) >= 0
        source.seek(0)
        reader = pa.ipc.open_stream(source, options=pa.ipc.IpcReadOptions(included_fields=included))
        for _ in range(record["batch"]+1):
            batch = reader.read_next_batch()
        row = record["row"]
        assert batch["sim_id"][row].as_py() == record["file"]
        stride = record["stride"]
        time = np.frombuffer(batch["t"][row].as_buffer(), "<f8")[::stride]
        assert np.allclose(np.diff(time), record["dt"], atol=2e-5)
        assert index.min() >= 0 and index.max() < len(time)
        unique, inverse = np.unique(index.ravel(), return_inverse=True)
        arrays = [np.frombuffer(batch[k][row].as_buffer(), "<f4").reshape(record["dims"])[unique*stride]
                  for k in ("u", "v")]
        physical = F.interpolate(torch.from_numpy(np.stack(arrays, axis=1)), size=(32, 64), mode="area")
        field = physical[torch.from_numpy(inverse)].reshape(len(index), 20, 2, 32, 64).transpose(1, 2).contiguous()
    assert field.shape == (len(selection), 2, 20, 32, 64) and field.isfinite().all()
    times = time[index]
    rows = []
    for j, (boundary, rate) in enumerate(selection):
        assert np.allclose(np.diff(times[j]), rate*record["dt"], atol=2e-5)
        rows.append(dict(domain=record["domain"], group=int(record["group"]), file=record["file"],
                         panel=record["panel"], role="same_facility", rate=rate, member=0,
                         boundary=boundary, dt=rate*record["dt"],
                         origin=int((boundary - 19 * rate) // rate),
                         time_observed=float(time[boundary]),
                         time_start=float(time[boundary - 19 * rate]),
                         time_first_target=float(time[boundary + rate]),
                         time_last_target=float(time[boundary + 20 * rate])))
    if kind == "observed":
        assert torch.equal(field[::2, :, -1], field[1::2, :, -1])
    else:
        assert np.array_equal(times[::2, 1::2], times[1::2, :10])
        assert torch.equal(field[::2, :, 1::2], field[1::2, :, :10])
    return field, rows


def paths():
    key = digest(HERE / "freeze.json")[:20]
    return CACHE / f"{key}-issued.pt", CACHE / f"{key}-targets.pt"


def save(payload, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.part")
    torch.save(payload, tmp)
    tmp.replace(target)


@torch.inference_mode()
def issue(config):
    issued_file, future_file = paths()
    if issued_file.exists():
        record = json.loads((HERE / "issue.json").read_text())
        assert record["issued_sha256"] == digest(issued_file)
        print("Reusing byte-verified, already-issued observations.", flush=True)
        return
    assert not future_file.exists(), "targets already exist without an issuance receipt"
    set_device()
    engine = ReferenceIssue()
    support = Support()
    networks = {s: {arm: model_from(BASE / config["source_models"][str(s)][arm]["path"])
                   for arm in ARMS} for s in SEEDS}
    current_native = engine.native.native.net.net
    series, details, predictions = [], [], []
    for row in config["source_data"]:
        observed, meta = take_source(row, "observed")
        x = observed.cuda()
        steps = []
        hook = current_native.register_forward_pre_hook(lambda _,args: steps.append(int(args[1][0])))
        try:
            configure()
            bank = {"x": x, **engine(x)}
        finally:
            hook.remove()
        assert steps == [99, 66, 33, 0] and engine.denoises == 4*len(x)
        compare_simple(bank)
        native_defaults()
        bank["support"] = short_issues(x, support)
        output_fields = {k: v.cpu() for k, v in bank.items() if k in (*REFS, "simple_release")}
        indices = np.arange(len(x))
        for arm in ARMS:
            f = inputs(bank, indices, arm)
            for seed in SEEDS:
                delta, _, _ = output(networks[seed][arm], f, arm)
                output_fields[f"{arm}__{seed}"] = (bank[base_key(arm)] + delta).cpu()
        assert all(v.isfinite().all() and v.shape == observed.shape for v in output_fields.values())
        series.append(observed)
        predictions.append(output_fields)
        details.extend(dict(d, x_sha256=fingerprint(z), native_sha256=fingerprint(b), denoises=4,
                            steps=steps) for d, z, b in zip(meta, observed, output_fields["native"]))
        print(row["file"],len(meta),"windows issued from observations",flush=True)
    bank = {k: torch.cat([pred[k] for pred in predictions]) for k in predictions[0]}
    save(dict(x=torch.cat(series),rows=details,prediction=bank),issued_file)
    pd.DataFrame(details).to_csv(HERE / "issued.csv", index=False)
    writes(HERE / "issue.json", dict(freeze_sha256=digest(HERE / "freeze.json"),issued_path=issued_file.name,
        issued_sha256=digest(issued_file),observation_ledger_sha256=digest(HERE / "issued.csv"),
        native_calls=sum(d["denoises"] for d in details),windows=len(details),
        files=len({d["file"] for d in details}), issued_with_observed_only=True,
        confirmation_files_opened=0))
    print("Committed", len(details), "prediction sets before any target projection.", flush=True)


def targets(config):
    issued_file, target_file = paths()
    receipt = json.loads((HERE / "issue.json").read_text())
    assert receipt["issued_sha256"] == digest(issued_file)
    if target_file.exists():
        target_receipt = json.loads((HERE / "target.json").read_text())
        assert target_receipt["target_sha256"] == digest(target_file)
        return
    result = []
    identities = []
    for case in config["source_data"]:
        fields, rows = take_source(case, "target")
        result.append(fields)
        identities.extend(dict(info, target_sha256=fingerprint(z)) for info,z in zip(rows,fields))
    recorded = pd.read_csv(HERE / "issued.csv", float_precision="round_trip")
    meta = pd.DataFrame(identities)
    for key in ("file","member","origin","rate","boundary","time_observed"):
        assert (meta[key] == recorded[key]).all(), key
    meta.to_csv(HERE / "target_ledger.csv", index=False)
    save(dict(y=torch.cat(result),rows=identities),target_file)
    writes(HERE / "target.json", dict(issued_sha256=receipt["issued_sha256"],target_path=target_file.name,
        target_sha256=digest(target_file),target_ledger_sha256=digest(HERE / "target_ledger.csv"),
        exact_clock_pairs=len(meta)//2,physical_targets_at_common_clock=len(meta)*5,
        total_target_windows=len(meta),confirmed_files_opened=0))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze","issue","targets"))
    a = p.parse_args()
    config = lock()
    if a.action == "issue":
        issue(config)
    if a.action == "targets":
        targets(config)


if __name__ == "__main__":
    main()
