"""The fixed forecast pair, the one DiPred issue and legally observed support."""

import hashlib
import json
import os
from pathlib import Path

import pandas as pd
import torch

from direction_data import by_ref, prepare, subsets
from episode_data import Support
from history_basis import XOnlyCenter, source_identity
from kinematics_data import digest, physical
from dense_hindcast import sample_scale, support_error
from score_directions import IDS


HERE = Path(__file__).resolve().parent
COMPETENCE = HERE.parent / "native_joint_reliability/competence/receipt.json"
MODES = ("global_lead", "local_static", "local_dynamic", "displaced", "pair_only")


def initial_fraction():
    return json.loads(COMPETENCE.read_text())["constant"]


def identity(role):
    return dict(source=source_identity(role), code=digest(Path(__file__)),
                observed_hindcast=digest(HERE.parent / "signed_residual_estimability/dense_hindcast.py"),
                previous_train_constant=digest(COMPETENCE), new_native_calls=0)


@torch.inference_mode()
def derive(role, raw, ids, history, support):
    receipt = identity(role)
    code = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()[:18]
    folder = Path(os.getenv("DIPRED_LOCAL_COMPLEMENTARITY_CACHE", "/tmp/dipred-local-complementarity-v1"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{role}_{code}.pt"
    rows = [raw["meta"][i] for i in ids]
    if path.is_file():
        data = torch.load(path, map_location="cpu")
        assert data["receipt"] == receipt and data["meta"] == rows
        return data
    c, observed = [], []
    for ix in (ids[i:i+24] for i in range(0, len(ids), 24)):
        x = raw["x"][ix].cuda().float().contiguous()
        fixed, *_ = history(x)
        c.append(physical(fixed).cpu())
        observed.append(support_error(x, support).cpu())
    data = dict(meta=rows, receipt=receipt, h=torch.cat(c), observed_error=torch.cat(observed))
    assert data["h"].isfinite().all() and data["observed_error"].isfinite().all()
    stage = path.with_suffix(f".{os.getpid()}.tmp")
    torch.save(data, stage)
    stage.replace(path)
    print("prepared physically aligned history and observed error", role, len(rows), flush=True)
    return data


def load_pool(roles):
    history = XOnlyCenter()
    support = Support()
    pieces = {}
    rows = []
    identities = {}
    for r in roles:
        raw = prepare(r)
        ids = subsets(raw, r)
        features = derive(r, raw, ids, history, support)
        refs = by_ref(raw["refs"][ids])
        rows.extend(features["meta"])
        identities[r] = features["receipt"]
        pack = dict(x=raw["x"][ids].float(), y=raw["y"][ids].float(), h=features["h"],
                    native=refs["native"], combo=refs["ordinary_logit"], error=features["observed_error"])
        for k, v in pack.items():
            assert v.isfinite().all(), (r, k)
            pieces.setdefault(k, []).append(v.cuda())
    table = pd.DataFrame(rows)
    assert not table.duplicated(IDS).any()
    return {k: torch.cat(v) for k, v in pieces.items()}, table, identities


def inputs(observed, h, combo, native, error):
    true_unit = sample_scale(observed)
    last = observed[:, :, -1:]
    motion = observed[:, :, -5:].diff(dim=2)
    phase = torch.linspace(.05, 1., 20, device=observed.device)[None, None, :, None, None]

    def change(v):
        return v - torch.cat((last, v[:, :, :-1]), dim=2)

    flow = (native - h, combo - h, h - last, combo - last, native - last,
            change(h), change(combo), change(native), motion.mean(2, keepdim=True).expand_as(h))
    field = torch.cat([*((f / true_unit).asinh() for f in flow),
                       phase.expand(len(h), 1, 20, *h.shape[-2:])], dim=1)
    context = torch.cat((motion, error), dim=1).div(true_unit).asinh().flatten(1, 2)
    return field, context
