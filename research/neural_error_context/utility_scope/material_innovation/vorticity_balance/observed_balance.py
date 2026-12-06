"""Preflight measured coordinates and an observed-only vorticity balance on used CFD files."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import torch

from acquire import HERE as CONTROLLED, fingerprint, paths
from kinematics_data import digest
from reserve import ARCH

HERE = Path(__file__).resolve().parent
COORDINATES = ("x", "y")


def grid(row):
    key = ("sim_id", *(k for a in COORDINATES for k in (a, f"{a}_shape_h", f"{a}_shape_w")))
    p = ARCH / row["geometry"] / "hf_dataset" / row["modality"] / row["shard"]
    with pa.memory_map(str(p)) as source:
        schema = pa.ipc.open_stream(source).schema
        cols = [schema.get_field_index(n) for n in key]
        assert min(cols) >= 0
        source.seek(0)
        reader = pa.ipc.open_stream(source, options=pa.ipc.IpcReadOptions(included_fields=cols))
        for _ in range(row["batch"] + 1):
            batch = reader.read_next_batch()
        j = row["row"]
        assert batch["sim_id"][j].as_py() == row["file"]
        coords = {}
        for axis in COORDINATES:
            h, w = (batch[f"{axis}_shape_{n}"][j].as_py() for n in ("h", "w"))
            raw = batch[axis][j].as_buffer()
            dtype = {4: "<f4", 8: "<f8"}[len(raw) // (h * w)]
            coords[axis] = np.frombuffer(raw, dtype=dtype).reshape(h, w).copy()
    assert tuple(row["dims"][1:]) == coords["x"].shape == coords["y"].shape
    x, y = coords["x"], coords["y"]
    assert np.allclose(x, x[:1], rtol=0, atol=1e-8) and np.allclose(y, y[:, :1], rtol=0, atol=1e-8)
    dx, dy = np.mean(np.diff(x[0])), np.mean(np.diff(y[:, 0]))
    assert np.allclose(np.diff(x[0]), dx, rtol=1e-4, atol=1e-8)
    assert np.allclose(np.diff(y[:, 0]), dy, rtol=1e-4, atol=1e-8)
    hashes = {axis: hashlib.sha256(value.tobytes()).hexdigest() for axis, value in coords.items()}
    return dict(file=row["file"], raw_dx=float(dx), raw_dy=float(dy), x_sha=hashes["x"], y_sha=hashes["y"],
                h=x.shape[0], w=x.shape[1])


def terms(known, dx, dy, dt):
    u, v = known.double().unbind(0)
    om = (v[:, 1:-1, 2:] - v[:, 1:-1, :-2]) / (2*dx)
    om -= (u[:, 2:, 1:-1] - u[:, :-2, 1:-1]) / (2*dy)
    omega = om[1:-1, 1:-1, 1:-1]
    rate = (om[2:, 1:-1, 1:-1] - om[:-2, 1:-1, 1:-1]) / (2*dt)
    gx = (om[1:-1, 1:-1, 2:] - om[1:-1, 1:-1, :-2]) / (2*dx)
    gy = (om[1:-1, 2:, 1:-1] - om[1:-1, :-2, 1:-1]) / (2*dy)
    laplace = (om[1:-1, 1:-1, 2:] + om[1:-1, 1:-1, :-2] - 2*omega) / dx**2
    laplace += (om[1:-1, 2:, 1:-1] + om[1:-1, :-2, 1:-1] - 2*omega) / dy**2
    return rate, gx, gy, laplace, u[1:-1, 2:-2, 2:-2], v[1:-1, 2:-2, 2:-2]


def row_metrics(x, dx, dy, dt):
    r, gx, gy, lap, u, v = terms(x, dx, dy, dt)
    fit, test = slice(0, 8), slice(10, 18)
    assert len(r) == 18 and r.shape[1:] == (28, 60)
    advection = u * gx + v * gy
    rate_test = r[test]
    current = advection[test]
    time_shifted = u[test].roll(3, dims=0)*gx[test] + v[test].roll(3, dims=0)*gy[test]
    balanced = r + advection
    fitted_diffusivity = (balanced[fit]*lap[fit]).sum() / lap[fit].square().sum().clamp_min(1e-24)
    prediction = (current - fitted_diffusivity * lap[test])
    terms_squared = {
        "time_tendency": rate_test,
        "advection_term": current,
        "advective_balance": rate_test + current,
        "advective_shifted": rate_test + time_shifted,
        "balance_with_fit_diffusion": rate_test + prediction,
    }
    result = {f"{k}_mean_square": z.square().mean().item() for k, z in terms_squared.items()}
    result.update(fit_effective_diffusivity=fitted_diffusivity.item(),
                  advection_tendency_inner=(current*rate_test).mean().item())
    assert np.isfinite(list(result.values())).all()
    return result



def same_clock(datum, coords):
    rows = []
    for i in range(0, len(datum["rows"]), 2):
        first, second = datum["rows"][i:i+2]
        x_fast, x_slow = datum["x"][i:i+2]
        assert first["file"] == second["file"] and first["boundary"] == second["boundary"]
        assert (first["rate"], second["rate"]) == (1, 2) and second["dt"] == 2*first["dt"]
        assert torch.equal(x_fast[:, 1::2], x_slow[:, -10:])
        location = coords[first["file"]]
        dx, dy = (location[f"raw_d{a}"] * 4 for a in COORDINATES)
        fast = (v[2:17:2] for v in terms(x_fast, dx, dy, first["dt"]))
        slow = (v[10:18] for v in terms(x_slow, dx, dy, second["dt"]))
        fast_rate, gx, gy, _, u, v = fast
        slow_rate, gx_slow, gy_slow, _, u_slow, v_slow = slow
        assert all(torch.equal(a, b) for a, b in ((gx, gx_slow), (gy, gy_slow), (u, u_slow), (v, v_slow)))
        adv = u*gx + v*gy
        for lead, (a, b, c) in enumerate(zip(fast_rate, slow_rate, adv)):
            rows.append(dict(file=first["file"], boundary=first["boundary"], observed_offset=2*lead-16,
                             u_dx_v_dy_power=c.square().mean().item(), narrow_tendency=a.square().mean().item(),
                             wide_tendency=b.square().mean().item(), narrow_balance=(a+c).square().mean().item(),
                             wide_balance=(b+c).square().mean().item(), difference=(a-b).square().mean().item()))
    assert len(rows) == 144
    return rows


def main():
    registration = CONTROLLED / "freeze.json"
    issued_file, _ = paths()
    verify = json.loads((CONTROLLED / "issue.json").read_text())
    assert verify["issued_sha256"] == digest(issued_file)
    # The byte-verified local archive includes NumPy metadata scalars.
    datum = torch.load(issued_file, map_location="cpu", weights_only=False)
    coords = {row["file"]: grid(row) for row in json.loads(registration.read_text())["source_data"]}
    table = list(coords.values())
    counts = {(row["x_sha"], row["y_sha"]) for row in table}
    assert len(coords) == 9 and len(counts) == 1 and datum["x"].shape == (36, 2, 20, 32, 64)
    assert set(coords) == {r["file"] for r in datum["rows"]}
    entries = []
    for row, obs in zip(datum["rows"], datum["x"]):
        assert fingerprint(obs) == row["x_sha256"] and row["denoises"] == 4
        loc = coords[row["file"]]
        dx, dy = (loc[f"raw_d{axis}"] * loc[key] / n for axis, key, n in (("x", "w", 64), ("y", "h", 32)))
        metrics = row_metrics(obs, dx, dy, float(row["dt"]))
        entries.append(dict(file=row["file"], boundary=row["boundary"], rate=row["rate"], dt=row["dt"],
                            dx=dx, dy=dy, **metrics))
    pd.DataFrame(table).to_csv(HERE / "coordinate_binding.csv", index=False)
    pd.DataFrame(entries).to_csv(HERE / "observed_errors.csv", index=False)
    common = same_clock(datum, coords)
    pd.DataFrame(common).to_csv(HERE / "common_observed_clock.csv", index=False)
    stamp = dict(code=digest(Path(__file__)), registration=digest(registration), issued_cache=digest(issued_file),
                 trajectory_files=len(coords), observed_windows=len(entries), common_observed_clocks=len(common), physical_targets_read=0,
                 native_calls=0, confirmation_opened=0)
    (HERE / "receipt.json").write_text(json.dumps(stamp, indent=2) + "\n")
    print("Verified coordinate grids and computed velocity-only balances for", len(entries), "issued histories", flush=True)


if __name__ == "__main__":
    main()
