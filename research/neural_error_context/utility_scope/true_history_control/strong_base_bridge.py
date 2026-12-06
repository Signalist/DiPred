"""Check the bounded rank-matched headroom on the fixed ordinary learned combination."""

import json
from pathlib import Path

import pandas as pd
import torch

from action_space import fitted_action, orthogonal
from analyze_alignment import paired
from coverage_splits import CYLINDER
from direction_data import by_ref, prepare, subsets, tiles
from history_basis import HERE, XOnlyCenter, geometry, native_defaults, prepare_pair, source_identity
from kinematics_data import device, digest, physical
from readout_data import VALID
from score_calibrator import METRICS
from score_differential import trace
from score_directions import IDS


@torch.inference_mode()
def main():
    device()
    native_defaults()
    history = XOnlyCenter()
    source = []
    root = HERE / "strong_base_bridge"
    root.mkdir(exist_ok=True)
    for role in VALID:
        raw = prepare(role)
        ids = subsets(raw, role)
        cursor = 0
        for meta, _, _, truth, h, lib, scale, _, _, _, _, _ in prepare_pair(role, history):
            batch = ids[cursor:cursor + len(meta)]
            cursor += len(meta)
            k = [j for j, r in enumerate(meta) if r["domain"] in ("source", CYLINDER)]
            if not k:
                continue
            refs = by_ref(raw["refs"][[batch[j] for j in k]])
            centre, q = [tiles(refs[v].cuda()) for v in ("ordinary_logit", "native")]
            history_lib = {name: x[k] for name, x in lib.items()}
            H = h[k]
            u, v, valid = geometry(centre, H, history_lib)
            a, b, common = orthogonal(centre, H, history_lib, (u, v), q)
            active = valid & common
            u, v, a, b = (x * active for x in (u, v, a, b))
            base, target = physical(centre), physical(truth[k])
            zero = torch.zeros_like(base)
            rows = [dict(meta[j], active=f) for j, f in zip(k, active.float().mean((1, 2, 3, 4)).tolist())]
            source.extend(trace(rows, "ordinary_logit", base, target, base, zero, zero))
            for arm, axes in (("history2", (u, v)), ("history3", (u, v, b)), ("native3", (u, v, a))):
                d = physical(fitted_action(truth[k] - centre, axes, scale[k]))
                source.extend(trace(rows, arm, base + d, target, base, zero, d))
        assert len(ids) == cursor
    raw = pd.DataFrame(source)
    assert not raw.duplicated(IDS + ["arm", "lead"]).any()
    raw.to_csv(root / "physical_leads.csv.gz", index=False)
    keys = ["role", "domain", "file", "rate", "arm"]
    scores = raw.groupby(keys)[list(METRICS[:5])].mean()
    for name, sample in (("first", raw.lead.eq(1)), ("early5", raw.lead.le(5)), ("late5", raw.lead.ge(16))):
        scores[name] = raw[sample].groupby(keys).mse.mean()
    scores = scores.reset_index()
    scores.to_csv(root / "files.csv", index=False)
    out = []
    for domain, sub in scores.groupby("domain"):
        for a, b in (("history2", "ordinary_logit"), ("history3", "history2"),
                     ("native3", "history3"), ("native3", "ordinary_logit")):
            for m in METRICS:
                result = paired(sub, m, "arm", a, b)
                out.append(dict(cohort=domain, arm=a, reference=b, metric=m, **result))
    pd.DataFrame(out).to_csv(root / "paired.csv", index=False)
    (root / "identity.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), solver=digest(HERE / "action_space.py"),
        inputs={r: source_identity(r) for r in VALID}, truth_diagnostic_only=True,
        new_native_evaluations=0, rows=len(raw)), indent=2) + "\n")
    print(len(raw), "offline strong-centre lead rows", flush=True)


if __name__ == "__main__":
    main()
