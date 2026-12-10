"""Audit same-cadence shifted origins in previously opened original files."""

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

from cadence_data import ROOT, registered, boundaries
from error_transfer.data import RAW
from external_data import read_window
from kinematics_data import digest
from state_data import OUT


HERE = Path(__file__).resolve().parent
SHIFTS = (0, 4, 8)


def tag(name):
    return hashlib.sha256(f"dipred-same-cadence:{name}".encode()).hexdigest()


def content(field):
    return hashlib.sha256(field.contiguous().numpy().tobytes()).hexdigest()


def measured(role):
    manifest = json.loads((OUT / "cache.json").read_text())
    rows = manifest["splits"][role]["rows"]
    files = sorted({row["file"] for row in rows}, key=tag)
    for name in files[:2]:
        supports = [row["origin"] for row in rows if row["file"] == name]
        with h5py.File(RAW / name, "r") as src:
            cap = min(src["u"].shape[0], src["v"].shape[0]) - 40 - SHIFTS[-1]
            start = sorted((s for s in supports if s <= cap), key=lambda s: tag(f"{name}:{s}"))[0]
            clips = np.stack([np.stack([src[v][start+o:start+o+40, ::2, ::2] for v in ("u", "v")])
                              for o in SHIFTS]).astype(np.float32)
        yield dict(role=role, domain="source", file=name, base_index=start, dt=None,
                   provenance=digest(OUT / "cache.json")), torch.from_numpy(clips)


def numerical(role):
    files = [row for row in registered(role) if row["domain"] == "numerical_cylinder"]
    for row in sorted(files, key=lambda r: tag(r["file"]))[:2]:
        length = (row["dims"][0] + row["stride"] - 1) // row["stride"]
        eligible = [b-19 for b in boundaries(length) if 0 <= b-19 <= length-40-SHIFTS[-1]]
        start = sorted(eligible, key=lambda s: tag(f'{row["file"]}:{s}'))[0]
        clips, times = read_window(row, [start+s for s in SHIFTS])
        assert np.allclose(np.array(times)-times[0], np.array(SHIFTS)*row["dt"], atol=3e-5)
        yield dict(role=role, domain=row["domain"], file=row["file"], base_index=start, dt=row["dt"],
                   provenance=digest(ROOT / "reservation.json")), clips


def audit():
    known = (("fit", measured), ("source_selection", measured),
             ("sim_fit", numerical), ("sim_validation", numerical))
    out = []
    for role, load in known:
        for info, clip in load(role):
            assert clip.shape == (3,2,40,32,64) and clip.isfinite().all()
            base = clip[0]
            for j, offset in enumerate(SHIFTS):
                later = clip[j]
                assert torch.equal(base[:, offset:], later[:, :40-offset])
                first = base[:, 20+offset:]
                second = later[:, 20:40-offset]
                assert torch.equal(first, second)
                out.append(dict(info, shift=offset, origin=info["base_index"]+offset,
                                common_targets=20-offset, x_sha=content(later[:, :20]),
                                y_sha=content(later[:, 20:]), common_target_sha=content(first)))
    table = pd.DataFrame(out)
    assert len(table) == 24 and table.groupby(["role","file"]).ngroups == 8
    table.to_csv(HERE / "pair_inventory.csv", index=False)
    (HERE / "pair_inventory.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), files=8, issued_windows=0, denoises=0, verified_windows=len(table),
        same_cadence=True, original_development_eligible=True, additional_independent_files_opened=0,
        inventory_sha=digest(HERE / "pair_inventory.csv"),
    ), indent=2) + "\n")
    print("Verified exact same-time physical frames for three origins on eight original files.")


if __name__ == "__main__":
    audit()
