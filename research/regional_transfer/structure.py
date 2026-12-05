"""Check spatial support, upstream usage, final correlation diagonals and signed projection variance."""

import json
import os
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from flow import RAW
from data import CONFIG, OUT, HERE, data, jsonout
from queries import BOXES, NAMES, PAIRS, field_factors, deviations
from members import Sampler
from context_net import predict
from forecast import Forecast


def evidence():
    manifest = json.loads(
        (Path(os.environ["DIPRED_SOURCE_ROOT"]) / "metadata/manifest.json").read_text()
    )
    archives = json.loads(
        (HERE.parent / "reference_error_states/inputs.json").read_text()
    )
    ids = {r["file"]: role for role, a in archives.items() for r in a["rows"]}
    ids.update(
        {n: "additional" for n in pd.read_csv(HERE / "additional_files.csv").file}
    )
    fit = json.loads((OUT / "fit.json").read_text())
    rows = []
    for k, rr in manifest["files"].items():
        for r in rr:
            f = r["file"]
            role = ids.get(f, "unused")
            train = f in fit["head_fit"]
            cal = f in fit["calibration"]
            rows.append(
                dict(
                    file=f,
                    re=r["re"],
                    source_group=k,
                    role=role,
                    backbone_gradient_first200=k == "train",
                    backbone_calibration_group=k == "calibration",
                    old_point_and_old_scale_gradient=role == "fit",
                    old_checkpoint_selection=role == "source_selection",
                    new_center_and_scale_gradient=train,
                    inside_calibration=train,
                    held_calibration_and_final_corr=cal,
                    new_selection=role == "source_selection",
                    new_point_gradient=role == "fit",
                )
            )
    actual = {f.name for f in RAW.glob("*.h5")}
    known = {r["file"] for r in rows} | {d["excluded"] for d in manifest["duplicates"]}
    assert actual == known
    pd.DataFrame(rows).to_csv(OUT / "file-use.csv", index=False)
    train = data("fit")
    obs = train["z"][:, :2]  # mean observed field for physical-domain geometry
    geo = []
    for name, (y, b, x, d, t, u) in BOXES:
        a = obs[:, :, y:b, x:d]
        assert (
            a.shape[-1] * a.shape[-2] == 64 and u - t == 5 and torch.isfinite(a).all()
        )
        geo.append(
            dict(
                query=name,
                area=64,
                leads=5,
                finite_fraction=float(torch.isfinite(a).float().mean()),
                spatial_std_u=float(a[:, 0].std((-1, -2)).mean()),
                spatial_std_v=float(a[:, 1].std((-1, -2)).mean()),
            )
        )
    pd.DataFrame(geo).to_csv(OUT / "supports.csv", index=False)
    jsonout(
        "inventory.json",
        dict(
            directory=str(RAW),
            known_physical_files=len(actual),
            unique=len(rows),
            excluded=manifest["duplicates"],
            new_unlisted=[],
            unused=[r["file"] for r in rows if r["role"] == "unused"],
            acquisition="existing measured archive",
            backbone_frame_range=manifest["fit_frames"],
        ),
    )


@torch.inference_mode()
def structure():
    model = Forecast()
    lock = json.loads((OUT / "lock.json").read_text())
    p = model.p[lock["center"], "held"]
    d = data("source_selection")
    z = d["z"][:1].cuda()
    s = predict(model.net, z, "risk").clamp_min(0.0002) * p["cal"]
    full = torch.arange(2 * 20 * 32 * 64, device="cuda").reshape(2, 20, 32, 64)
    records = []
    check = []
    for name, par in [("legacy", model.old), ("M3", p)]:
        for kind in ("separable", "joint"):
            for original in [True, False] if name == "legacy" else [False]:
                cy, tx = field_factors(par, kind, original)
                gam = 0 if original else 0.05
                uv = [torch.linalg.eigvalsh(k) for k in (cy, tx)]
                diag = max(float((k.diag() - 1).abs().max()) for k in (cy, tx))
                assert diag < 1e-5 and min(float(k.min()) for k in uv) > -1e-5
                records.append(
                    dict(
                        stage=name,
                        kind=kind,
                        per_factor=original,
                        global_shrink=gam,
                        min_cy=float(uv[0].min()),
                        min_tx=float(uv[1].min()),
                        max_cy=float(uv[0].max()),
                        max_tx=float(uv[1].max()),
                        max_diag_deviation=diag,
                    )
                )
                fast = deviations(s, cy, tx, gam)
                for c in [0, 1]:
                    coords = [
                        full[c, t:u, y:b, x:d].flatten()
                        for _, (y, b, x, d, t, u) in BOXES
                    ]
                    queries = [(v, torch.ones_like(v)) for v in coords]
                    for i, j in PAIRS:
                        queries.append(
                            (
                                torch.cat([coords[i], coords[j]]),
                                torch.cat(
                                    [
                                        torch.ones_like(coords[i]),
                                        -torch.ones_like(coords[j]),
                                    ]
                                ),
                            )
                        )
                    for k, (v, sign) in enumerate(queries):
                        ax = (v // 40960) * 32 + (v // 64) % 32
                        bx = ((v // 2048) % 20) * 64 + v % 64
                        A = cy[ax[:, None], ax] * tx[bx[:, None], bx]
                        w = s.flatten()[v].double() * sign / 320
                        var = (1 - gam) * (w @ A @ w) + gam * (w @ w)
                        rel = float(abs(fast[0, c, k] ** 2 - var) / var)
                        assert rel < 2e-10, (name, kind, k, rel)
                        check.append(
                            dict(
                                stage=name,
                                kind=kind,
                                per_factor=original,
                                channel=c,
                                query=NAMES[k],
                                relative_error=rel,
                            )
                        )
    pd.DataFrame(records).to_csv(OUT / "factor-spectra.csv", index=False)
    pd.DataFrame(check).to_csv(OUT / "dense-projection-check.csv", index=False)
    print(
        "independent dense checks",
        len(check),
        "worst",
        max(r["relative_error"] for r in check),
    )


if __name__ == "__main__":
    evidence()
    structure()
