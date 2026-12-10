"""Run the frozen local response on the previously opened facility replay."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from episode_data import HERE, SCOPE, device, file_hash, observed_stats, Support, ANCHOR
from direction_data import features_from, physical
from strong_center import frozen_center
from cadence_data import Context, AMP
from replay_development import packets
from local_response import ARMS, adapt_inputs, uniform_estimate
from score_adaptation import checkpoints, summaries
from score_differential import trace
from state_data import UNIT, Native
from fit_state import restored


@torch.inference_mode()
def run(output, seeds, steps, arms):
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    context = Context()
    h_plus = frozen_center()
    aux = Support()
    native = Native()
    simple = restored("simple_fit", 42)
    models, weights = checkpoints(output, seeds, steps, arms)
    out = output / "development"
    out.mkdir(exist_ok=True)
    results = []
    for role in ("meshgraphnets", "ntnu"):
        for packet, meta in packets(role):
            x, y, b, v = [packet[k].cuda().contiguous() for k in ("x", "y", "b", "v")]
            ctx, ref = context(x, b, v)
            with torch.autocast(device_type="cuda", dtype=AMP):
                h = h_plus(*[ctx[k].float() for k in ("hist", "support", "history_issue", "center", "scale")], None)
            ref["strong_H"] = h
            ref["simple_refit"] = b + UNIT * simple.encoder((x - native.mean) / native.std,
                                                            (b - native.mean) / native.std)
            if "linear" in packet:
                ref["linear"] = packet["linear"].cuda()
            data = features_from(x, ctx["support"].float(), ref)
            data.update(observed_stats(x, aux))
            for key in ("mag", "odd", "u"):
                data[key] = data[key].half()
            zero = torch.zeros_like(h)
            d = physical(uniform_estimate(data["gram"], data["cross"], data["u"][:, 0].float())
                         * data["unit"][..., None])
            for seed in seeds:
                header = [dict(r, seed=seed, rate=r.get("rate", 1)) for r in meta]
                for a, p in ref.items():
                    results.extend(trace(header, a, p, y, h, zero, zero))
                results.extend(trace(header, "uniform_local", h + d, y, h, zero, d))
                for a in arms:
                    p = physical(models[a, seed](*adapt_inputs(data, slice(None), a)))
                    results.extend(trace(header, a, h + p, y, h, zero, p))
            print(role, meta[0]["file"], len(meta), flush=True)
    raw = pd.DataFrame(results)
    raw.to_csv(out / "physical_leads.csv.gz", index=False)
    summaries(raw, out)
    exact = {r: file_hash(SCOPE / f"cohorts/ntnu/{r}_cache.json") for r in ("meshgraphnets", "ntnu")}
    (out / "scope.json").write_text(json.dumps(dict(weights=weights, center=file_hash(ANCHOR),
        opened_facility_caches=exact, extra_native_calls=0, new_confirmation_records=0), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", nargs="+", type=int, default=[42])
    p.add_argument("--steps", type=int, default=1800)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    p.add_argument("--out", type=Path, default=HERE / "screen")
    args = p.parse_args()
    run(args.out, args.seeds, args.steps, args.arms)
