"""Register a clock-separated PIV panel and read exact observed or target frame ranges."""

import argparse
import hashlib
from pathlib import Path
import struct
from zipfile import ZIP_STORED, ZipFile

import numpy as np
import torch
import torch.nn.functional as F

from acquire_poitiers import CACHE, CASES, GRID, HERE, METADATA, coordinates, metadata, sha_file, write
from lock_models import LOCK, lock_models
from run_innovations import read_json

SOURCE_DIAMETER = .03
PIV_DIAMETER = .05
VELOCITY_RATIO = PIV_DIAMETER/SOURCE_DIAMETER
CLOCK_RATIO = (SOURCE_DIAMETER/PIV_DIAMETER)**2
ORIGINS = (0, 160, 320, 480, 640, 800, 960)
REGISTRATION = HERE / "registration.json"
CASES_DIR = HERE / "cases"
CLOCK_TOLERANCE = .00051
LEADS = 20
TARGET_GRID = (32, 64)
# These are the min/max of the published old projected numerical coordinates,
# measured from the byte-pinned Arrow grid and shared by all frozen models.
SOURCE_PROJECTED_BOUNDS_M = ((.004795882352941176, .3233041176470588), (.008132677165354332, .17616732283464567))


def npy_header(stream):
    version = np.lib.format.read_magic(stream)
    assert version in ((1, 0), (2, 0))
    read = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = read(stream)
    assert not fortran and not dtype.hasobject
    return shape, dtype


def frame_member(path, key, indices):
    """Read only selected rows from one C-order NPY member of the verified NPZ."""
    name = f"{key}.npy"
    with ZipFile(path) as z, z.open(name) as member:
        entry = z.getinfo(name)
        shape, dtype = npy_header(member)
        start = member.tell()
        assert indices.ndim == 1 and len(indices) == LEADS
        assert np.all(np.diff(indices) == 1) and 0 <= indices[0] <= indices[-1] < shape[0]
        frame_size = int(np.prod(shape[1:]))*dtype.itemsize
        count = len(indices)*frame_size
        relative = start+int(indices[0])*frame_size
        if entry.compress_type == ZIP_STORED:
            with path.open("rb") as raw:
                raw.seek(entry.header_offset)
                record = struct.unpack("<4s5H3I2H", raw.read(30))
                assert record[0] == b"PK\x03\x04" and raw.read(record[-2]) == name.encode()
                raw.seek(record[-1]+relative, 1)
                payload = raw.read(count)
        else:
            member.seek(relative)
            payload = member.read(count)
    if len(payload) != count:
        raise OSError(f"{path.name}: short {key} frame read")
    return np.frombuffer(payload, dtype=dtype).reshape(len(indices), *shape[1:])


def raw_time(path):
    with np.load(path, allow_pickle=False) as z:
        return z["time"]


def case_registration(case):
    lock_models()
    supplier = metadata()
    published = supplier["files"][case]
    path = CACHE / published["name"]
    CASES_DIR.mkdir(exist_ok=True)
    out = CASES_DIR / f"{case}_registration.json"
    pins = dict(code=sha_file(Path(__file__)), models=sha_file(LOCK), publisher=sha_file(METADATA),
                archive=published)
    if out.exists():
        known = read_json(out)
        assert known["bindings"] == pins
        return known
    assert sha_file(path, "md5") == published["md5"]
    geom = coordinates(path)
    time = raw_time(path)
    assert time.ndim == 1 and np.all(np.diff(time) > 0)
    runs, drops = [], []
    for origin in ORIGINS:
        tt = time[origin:origin+2*LEADS]
        row = dict(file=published["name"], provider_id=published["id"], group=int(case), case=case,
                   origin=origin, observed_frames=[origin, origin+19], target_frames=[origin+20, origin+39],
                   domain="poitiers_measured_elastic_cylinder", panel="external_pressure", member=0)
        if len(tt) != 2*LEADS or not np.allclose(np.diff(tt), .10, atol=CLOCK_TOLERANCE, rtol=0):
            drops.append(dict(row, reason="invalid_or_nonregistered_cadence"))
            continue
        median = float(np.median(np.diff(tt)))
        eq = median*CLOCK_RATIO
        discrepancy = abs(eq-.04)/.04
        assert .01 < discrepancy < .15
        runs.append(dict(row, rate=2, actual_dt_s=median, source_equivalent_dt_s=eq,
                         rate_deviation=discrepancy, observed_start_s=float(tt[0]),
                         observed_end_s=float(tt[19]), target_last_s=float(tt[-1])))
    assert runs, f"{case} has no qualified windows"
    proof = dict(bindings=pins, geometry=geom, registered_runs=runs, failed_runs=drops,
                 external_velocity_values_read=0)
    write(out, proof)
    return proof


def registration():
    cohorts = {case: case_registration(case) for case in CASES}
    geometry = read_json(GRID)
    assert geometry["publisher"] == sha_file(METADATA) and set(geometry["cases"]) == set(CASES)
    assert all(a["geometry"] == geometry["cases"][case] for case,a in cohorts.items())
    if REGISTRATION.exists():
        proof = read_json(REGISTRATION)
        assert proof["code"] == sha_file(Path(__file__)) and proof["geometry"] == sha_file(GRID)
        assert proof["models"] == sha_file(LOCK)
        return proof
    rows = [r for q in cohorts.values() for r in q["registered_runs"]]
    drops = [r for q in cohorts.values() for r in q["failed_runs"]]
    proof = dict(code=sha_file(Path(__file__)), models=sha_file(LOCK), publisher=sha_file(METADATA),
                 geometry=sha_file(GRID), registered_runs=rows, failed_runs=drops,
                 case_registration={c:sha_file(CASES_DIR / f"{c}_registration.json") for c in CASES},
                 archive_identity={c:q["bindings"]["archive"] for c,q in cohorts.items()},
                 area_input_shape=list(TARGET_GRID), source_projected_bounds_m=SOURCE_PROJECTED_BOUNDS_M,
                 exterior_diameter_m=PIV_DIAMETER, source_diameter_m=SOURCE_DIAMETER,
                 external_velocity_values_read_at_registration=0)
    write(REGISTRATION, proof)
    print(len(rows), "metadata-qualified windows;", len(drops), "excluded for time", flush=True)
    return proof


def velocity(path, row, part):
    if part not in ("observed", "target"):
        raise ValueError("select observed or target")
    first, last = row[f"{part}_frames"]
    i = np.arange(first, last+1)
    data = frame_member(path, "velocities", i)
    mask = frame_member(path, "mask", i)
    times = frame_member(path, "time", i)
    with np.load(path, allow_pickle=False) as z:
        x, y, scale = (z[k] for k in ("x", "y", "norm_values"))
    assert np.isfinite(scale).all() and scale.shape == (2, 2) and np.all(scale[1]>scale[0])
    assert np.isfinite(mask).all() and np.isin(mask, (0, 1)).all()
    assert np.allclose(np.diff(times), row["actual_dt_s"], rtol=0, atol=CLOCK_TOLERANCE)
    assert np.allclose(np.abs(np.diff(x)), np.abs(np.diff(x)).mean(), rtol=1e-4)
    assert np.allclose(np.abs(np.diff(y)), np.abs(np.diff(y)).mean(), rtol=1e-4)
    if x[1]<x[0]:
        data, mask = data[:, :, ::-1], mask[:, :, ::-1]
    if y[1]<y[0]:
        data, mask = data[:, ::-1], mask[:, ::-1]
    measured = mask.astype(bool) & np.isfinite(data).all(axis=-1)
    decoded = data.astype(np.float32)*np.asarray(scale[1]-scale[0], dtype=np.float32)+scale[0].astype(np.float32)
    fill = np.zeros((LEADS, 1, 1, 2), dtype=np.float32)
    if part == "observed":
        body = frame_member(path, "cyl_displ", i)
        differential = np.diff(body)/np.diff(times)
        assert np.isfinite(differential).all()
        fill[:, 0, 0, 1] = np.concatenate((differential[:1], differential))
    field = np.where(measured[..., None], decoded, fill)
    z = F.interpolate(torch.from_numpy(field).permute(0,3,1,2), size=TARGET_GRID, mode="area")
    coverage = F.interpolate(torch.from_numpy(measured).float()[:,None], size=TARGET_GRID, mode="area")
    valid = coverage[:,0].ge(1-1e-6)
    assert torch.isfinite(z).all() and valid.sum(dim=(1,2)).min()>=.70*TARGET_GRID[0]*TARGET_GRID[1]
    return z.transpose(0,1).contiguous(), valid


def fov_report(record):
    geom = read_json(GRID)
    out = {}
    for run in record["registered_runs"]:
        c = run["case"]
        if c in out:
            continue
        g = geom["cases"][c]
        out[c] = dict(
            x_over_d=[k/50 for k in g["x_mm"]], y_over_d=[k/50 for k in g["y_mm"]],
            mapped_extent_m=[(g["x_mm"][1]-g["x_mm"][0])*.0006, (g["y_mm"][1]-g["y_mm"][0])*.0006],
            diameter_m=PIV_DIAMETER, origin_x_over_d=0.0, origin_y_over_d=0.0)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.parse_args()
    contract = registration()
    write(HERE / "field_of_view.json", fov_report(contract))
