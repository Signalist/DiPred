"""Issue frozen coarse-cadence forecasts on paired physical times and views."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow as pa
import torch
import torch.nn.functional as F

from acquire import ARCH, fingerprint, save
from acquire_poitiers import CACHE, sha_file, write
from issue_external import ExternalForecaster
from lock_models import LOCK
from matched_modality import ISSUE as BASE_ISSUE, paths as base_paths, validate
from register_modality import REGISTER, register
from ridge_data import FOLDS
from run_innovations import read_json
from train_prefix import configure
from train_ridge import RUNS, SEEDS

ROOT = Path(__file__).resolve().parent
PLAN = ROOT / "registry.json"
GRID = (32, 64)
COMMON = (28, 62)
NATIVE_STEPS = [99, 66, 33, 0]
VIEWS = ("complete", "cropped")
STRIDES = (7, 8)
REFS = ("native", "ordinary_ridge", "strong_state_history", "simple_refit", "strong_direct", "prior_final")
MODES = ("strict_full", "fit_blend", "full", "rec_aligned", "rec_reflected", "par_aligned", "par_reflected")


def definition():
    cohort = register()
    original, _ = base_paths()
    validate(original)
    weights = {}
    for seed in SEEDS:
        for fold in range(len(FOLDS)):
            for arm in ("with_native", "without_native"):
                folder = RUNS / f"history_anchor_{arm}_{seed}_{fold}"
                proof = read_json(folder / "receipt.json")
                digest = sha_file(folder / "step320.pt")
                assert proof["products"]["step320.pt"] == digest
                weights[f"{seed}_{fold}_{arm}"] = digest
    object_ids = {record["file"]: dict(shard=record["shard"], size=record["shard_size"],
                  time=record["time_sha256"], dims=record["dims"], boundaries=record["ends"])
                  for record in cohort["original_records"]}
    result = dict(protocol=sha_file(ROOT/"PROTOCOL.md"), code=sha_file(__file__), models=sha_file(LOCK),
                  previous_issue=sha_file(BASE_ISSUE), original_registration=sha_file(REGISTER),
                  head_weights=weights, cases=object_ids, strides=list(STRIDES), rate_code=2,
                  native_steps=NATIVE_STEPS, available_views=list(VIEWS), targets_already_development=True)
    if PLAN.exists():
        assert result == read_json(PLAN)
    else:
        write(PLAN, result)
    return cohort["original_records"]


def steps(record, kind):
    indices = np.arange(-19, 1) if kind == "observed" else np.arange(1, 21)
    cuts = [(end, stride) for end in record["ends"] for stride in STRIDES]
    offsets = np.stack([end * record["stride"] + stride * indices for end, stride in cuts])
    return cuts, offsets


def raw_fields(record, kind):
    assert kind in ("observed", "target")
    path = ARCH / record["geometry"] / "hf_dataset" / record["modality"] / record["shard"]
    assert path.stat().st_size == record["shard_size"]
    cuts, indices = steps(record, kind)
    unique, inverse = np.unique(indices, return_inverse=True)
    with pa.memory_map(str(path)) as source:
        schema = pa.ipc.open_stream(source).schema
        fields = [schema.get_field_index(n) for n in ("sim_id", "u", "v", "t")]
        assert min(fields) >= 0
        source.seek(0)
        stream = pa.ipc.open_stream(source, options=pa.ipc.IpcReadOptions(included_fields=fields))
        for _ in range(record["batch"] + 1):
            batch = stream.read_next_batch()
        row = record["row"]
        assert batch["sim_id"][row].as_py() == record["file"]
        time = np.frombuffer(batch["t"][row].as_buffer(), "<f8")
        assert np.allclose(np.diff(time), .005, atol=2e-5)
        assert indices.min() >= 0 and indices.max() < len(time)
        values = [np.frombuffer(batch[name][row].as_buffer(), "<f4").reshape(record["dims"])[unique]
                  for name in ("u", "v")]
        field = torch.from_numpy(np.stack(values, axis=1))
        index = torch.from_numpy(inverse).reshape(indices.shape)
        field = field[index].transpose(1, 2).contiguous()
        times = time[indices].copy()
    assert field.isfinite().all() and tuple(field.shape[:3]) == (4, 2, 20)
    for t, (_, stride) in zip(times, cuts):
        assert np.allclose(np.diff(t), .005 * stride, atol=2e-5)
    return cuts, field, times


def central_crop(x):
    h, w = x.shape[-2:]
    assert h % GRID[0] == w % GRID[1] == 0
    margin_h, margin_w = 2 * h // GRID[0], w // GRID[1]
    return x[..., margin_h:-margin_h, margin_w:-margin_w]


def area(x, shape):
    n, c, t, h, w = x.shape
    grid = F.interpolate(x.transpose(1, 2).reshape(n*t, c, h, w), size=shape, mode="area")
    return grid.reshape(n, t, c, *shape).transpose(1, 2).contiguous()


def artifact(record):
    return CACHE / f"clock-view-{sha_file(PLAN)[:14]}-{Path(record['file']).stem}.pt"


def field_at(shared, seeded, position):
    point = {k: shared[k][position] for k in REFS}
    point.update({f"{s}_{k}": values[k][position] for s, values in seeded.items() for k in MODES})
    return point


def issue_case(record, bounds, old, engine):
    nfile = record["file"]
    cuts, raw, times = raw_fields(record, "observed")
    x_complete = area(raw, GRID)
    x_cropped = area(central_crop(raw), GRID)
    assert torch.equal(x_complete[::2, :, -1], x_complete[1::2, :, -1])
    assert torch.equal(x_cropped[::2, :, -1], x_cropped[1::2, :, -1])
    addresses = [bounds[(nfile, end)] for end in record["ends"]]
    assert torch.equal(x_complete[1::2], old["x"][addresses])
    output, data, rows = {}, {}, []
    for view, x in zip(VIEWS, (x_complete, x_cropped)):
        positions = [0, 2] if view == "complete" else list(range(4))
        torch.cuda.synchronize()
        begin = perf_counter()
        common, seeded, _ = engine(x[positions].cuda(), 2)
        torch.cuda.synchronize()
        wall = (perf_counter()-begin)*1000
        assert engine.spatial.engine.reference.denoises == 4*len(positions)
        issued = [field_at(common, seeded, j) for j in range(len(positions))]
        known = [field_at(old["shared"], old["pred"], j) for j in addresses]
        tensors = iter(issued)
        archived = iter(known)
        batches = [next(tensors) if j in positions else next(archived) for j in range(4)]
        output[view] = {k: torch.stack([p[k] for p in batches]) for k in batches[0]}
        data[view] = x
        for j, ((end, stride), time) in enumerate(zip(cuts, times)):
            rows.append(dict(file=nfile, group=int(record["group"]), case=str(record["group"]),
                        origin=int(end*record["stride"]-19*stride), boundary=int(end), stride=stride, view=view,
                        observed_end_s=float(time[-1]), actual_dt_s=stride*.005, source_equivalent_dt_s=stride*.005,
                        x=fingerprint(x[j]), native=fingerprint(output[view]["native"][j]),
                        new_denoises=4 if j in positions else 0,
                        batch_wall_ms=wall if j in positions else None))
    assert sum(row["new_denoises"] for row in rows) == 24
    return dict(data=data, predictions=output, rows=rows)


def issue(smoke):
    records = definition()
    configure()
    existing, _ = base_paths()
    old = torch.load(existing, map_location="cpu", weights_only=False)
    bounds = {(r["file"], r["boundary"]): j for j, r in enumerate(old["rows"]) if r["rate"] == 2}
    assert len(bounds) == 32
    engine = ExternalForecaster()
    inventory = []
    for record in records[:1] if smoke else records:
        path = artifact(record)
        receipt = path.with_suffix(".json")
        if receipt.exists():
            proof = read_json(receipt)
            assert proof["tensor"] == sha_file(path) and proof["definition"] == sha_file(PLAN)
        else:
            pack = issue_case(record, bounds, old, engine)
            save(pack, path)
            proof = dict(file=record["file"], definition=sha_file(PLAN), tensor=sha_file(path),
                         new_denoises=24, total=8, target_frames_read=0)
            write(receipt, proof)
        inventory.append(dict(proof, path=path.name))
        print(record["file"], "issued", proof["total"], "windows", flush=True)
    if not smoke:
        assert len(inventory) == 16
        write(ROOT/"issue.json", dict(registry=sha_file(PLAN), windows=128, new_denoises=384,
                                     archived_windows=32, target_frames_read=0, records=inventory))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    issue(parser.parse_args().smoke)
