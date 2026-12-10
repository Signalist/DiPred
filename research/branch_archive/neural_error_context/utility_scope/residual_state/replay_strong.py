"""Replay the frozen strong-center state on the existing development facilities."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from causal_state import HERE, ARMS, state_inputs
from direction_data import device, features_from, physical, file_hash
from cadence_data import AMP, Context, SCOPE
from score_differential import trace
from replay_development import packets
from run_state import scoring_program
from strong_center import ANCHOR, frozen_center


@torch.inference_mode()
def run(folder, seeds, steps):
    device()
    torch.backends.cudnn.allow_tf32 = True
    context = Context()
    anchor = frozen_center()
    models, weights = scoring_program().models(folder, seeds, steps, ARMS)
    out = folder / "development"
    out.mkdir(exist_ok=True)
    rows = []
    for role in ("meshgraphnets", "ntnu"):
        for raw, meta in packets(role):
            x, y, b, v = [raw[n].cuda().contiguous() for n in ("x", "y", "b", "v")]
            ctx, refs = context(x, b, v)
            with torch.autocast(device_type="cuda", dtype=AMP):
                history = (*[ctx[n].float() for n in ("hist", "support", "history_issue", "center", "scale")], None)
                h = anchor(*history)
            refs["strong_frozen_history"] = h
            z = features_from(x, ctx["support"].float(), refs)
            for name in ("mag", "odd", "u"):
                z[name] = z[name].half()
            zero = torch.zeros_like(h)
            for seed in seeds:
                head = [dict(r, seed=seed) for r in meta]
                for a, field in refs.items():
                    rows.extend(trace(head, a, field, y, h, zero, zero))
                for a in ARMS:
                    d = physical(models[a, seed](*state_inputs(z, slice(None), a)))
                    rows.extend(trace(head, a, h + d, y, h, zero, d))
            print(role, meta[0]["file"], len(meta), flush=True)
    data = pd.DataFrame(rows)
    key = ["role", "domain", "seed", "arm", "file"]
    fields = ["mse", "dynamic", "mean_field", "lag1", "lag4", "fluctuation", "fluct_corr", "energy", "dot"]
    f = data.groupby(key)[fields].mean()
    for name, select in (("first", data.lead == 1), ("early5", data.lead <= 5), ("late5", data.lead >= 16)):
        f[name] = data[select].groupby(key).mse.mean()
    f.to_csv(out / "files.csv")
    f.groupby(level=key[:4]).mean().to_csv(out / "domains.csv")
    data.to_csv(out / "physical_leads.csv.gz", index=False)
    identities = {role: file_hash(SCOPE / f"cohorts/ntnu/{role}_cache.json") for role in ("meshgraphnets", "ntnu")}
    (out / "scope.json").write_text(json.dumps(dict(weights=weights, center=file_hash(ANCHOR),
        loaded_prior_cache=identities, extra_native_calls=0, new_confirmation_records=0), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "strong_replicate")
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 109])
    a = p.parse_args()
    run(a.out, a.seeds, a.steps)
