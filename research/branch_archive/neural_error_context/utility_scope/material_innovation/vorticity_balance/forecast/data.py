"""Bind original numerical trajectory roles, clocks and previously issued forecasts."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import HERE as CONTROLLED, fingerprint
from balance_leads import real_clock
from cadence_data import registered
from fit_anchor_factor import KEY, OUT as ANCHORS, registry
from fit_material import REFERENCES, banks, set_device
from kinematics_data import digest
from neural_frozen_archive import require
from observed_balance import grid
from residual_neural import assemble
from tangent_blend import endpoints, test_selection

HERE = Path(__file__).resolve().parent
CACHE = Path(os.getenv("DIPRED_VORTICITY_FORECAST_CACHE", "/tmp/dipred-vorticity-forecast-v1"))
PANELS = ("fit", "source_held", "registered_replay")


def geometry():
    config = json.loads((CONTROLLED / "freeze.json").read_text())["source_data"]
    all_rows = [a for role in ("sim_fit", "sim_validation") for a in registered(role)
                if a["domain"] == "numerical_controlled_cylinder"] + config
    assert len(all_rows) == 43 and len({r["file"] for r in all_rows}) == 43
    grids = {r["file"]: grid(r) for r in all_rows}
    assert len({(r["x_sha"], r["y_sha"]) for r in grids.values()}) == 1
    return {r["file"]: dict(grids[r["file"]], dt=r["dt"], group=int(r["group"])) for r in all_rows}


@torch.inference_mode()
def collect():
    set_device()
    CACHE.mkdir(parents=True, exist_ok=True)
    frozen = ANCHORS / "receipt.json"
    receipt = json.loads(frozen.read_text())
    data, index, lineage = banks()
    (fit, fi), (held, di) = assemble(data, index)
    held, di = test_selection(held, di)
    fg, fi = test_selection(fit, fi)
    dg = held
    assert len(fg["x"]) == 224 and len(dg["x"]) == 48
    archived, ai, old, truth_path, truth_hash = registry()
    future = torch.load(require(truth_path, truth_hash), map_location="cpu", weights_only=False)
    assert all(ai[k].tolist() == [v[k] for v in future["rows"]] for k in KEY)
    archived["y"] = future["y"].cuda()
    geometries = geometry()
    inventory, stamp = [], {}
    panel_fields = ((fg, dg, archived), (fi, di, ai), (None, None, old))
    across = []
    for role, bank, labels, prior in zip(PANELS, *panel_fields):
        counts = {"fit": (224,28), "source_held": (48,6), "registered_replay": (36,9)}
        assert (len(labels), labels.file.nunique()) == counts[role]
        across.append(set(labels.file))
        real_clock(labels, bank)
        a,b,c,_ = endpoints(bank, receipt, prior)
        fields = {k: bank[k].cpu() for k in ("x", "y", *REFERENCES)}
        fields.update(history_endpoint=a.cpu(), native_endpoint=b.cpu(), midpoint=c.cpu())
        records = []
        for i, row in enumerate(labels.to_dict("records")):
            info = geometries[row["file"]]
            dt = float(row["rate"]) * info["dt"]
            if np.isfinite(row.get("dt", np.nan)):
                assert np.isclose(dt, row["dt"], rtol=1e-6)
            records.append(dict(**{k: row[k] for k in KEY}, panel=role, dt=dt, group=info["group"],
                                dx=4*info["raw_dx"], dy=4*info["raw_dy"], x_coordinate_sha=info["x_sha"],
                                y_coordinate_sha=info["y_sha"], x_sha=fingerprint(fields["x"][i]),
                                y_sha=fingerprint(fields["y"][i]), native_sha=fingerprint(fields["native"][i])))
        path = CACHE / f"{role}.pt"
        pending = path.with_suffix(f".{os.getpid()}.staging")
        torch.save(dict(fields=fields, records=records), pending)
        pending.replace(path)
        stamp[role] = dict(cache_sha=digest(path), windows=len(labels), files=labels.file.nunique(),
                           reynolds_groups=sorted({r["group"] for r in records}),
                           prior_target_sha=truth_hash if role == "registered_replay" else None)
        inventory.extend(records)
        print(role, len(labels), labels.file.nunique(), "bound official windows", flush=True)
    assert sum(map(len,across)) == len(set.union(*across))
    pd.DataFrame(inventory).to_csv(HERE / "windows.csv", index=False)
    proof = dict(code=digest(Path(__file__)), endpoint_receipt=digest(frozen), source_lineage=lineage,
                 roles=stamp, window_manifest=digest(HERE / "windows.csv"), same_clock_verified=True,
                 new_native_calls=0, independent_confirmation_opened=0)
    (HERE / "data_receipt.json").write_text(json.dumps(proof, indent=2) + "\n")


def read():
    stamp = json.loads((HERE / "data_receipt.json").read_text())
    assert stamp["code"] == digest(Path(__file__)) and stamp["window_manifest"] == digest(HERE / "windows.csv")
    for role in PANELS:
        path = CACHE / f"{role}.pt"
        assert digest(path) == stamp["roles"][role]["cache_sha"]
        # This pinned local archive includes scalar metadata besides the tensors.
        record = torch.load(path, map_location="cpu", weights_only=False)
        tab = pd.DataFrame(record["records"])
        assert len(tab) == stamp["roles"][role]["windows"]
        yield role, {k:v.cuda() for k,v in record["fields"].items()}, tab


if __name__ == "__main__":
    collect()
