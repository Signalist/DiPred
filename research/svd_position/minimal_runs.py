"""Train missing fixed-λ runs with the frozen formal protocol; keep checkpoints local."""
import argparse
import json
from pathlib import Path

from .completion_data import PLAN
from .plot_data import read_manifest

TARGETS = (0.0001, 0.001, 0.003, 0.03, 0.3, 3., 30., 100.)
OBJECTIVES = {position: record["objective"] for position, record in PLAN["positions"].items()}


def missing_targets(report):
    previous = read_manifest(report / "plot_data")["runs"]
    previous.update(read_manifest(report / "final_plot_data")["new_runs"])
    exact = {(r["position"], r["lambda_value"]) for r in previous.values()
             if r["position"] in OBJECTIVES and r["objective"] == OBJECTIVES[r["position"]]
             and r["seed"] == PLAN["seed"] and r["phase"] == "full"
             and r["update_count"] == PLAN["formal_updates"] and r["mode"] != "projected"}
    return [(letter, value) for letter in OBJECTIVES for value in TARGETS if (letter, value) not in exact]


def train(cache, original, report, output):
    import torch
    from .train import (P, PositionCorrector, artifacts, configure, digest, known,
                        optimize, publish_json, save_run, target_cache)

    configure()
    fit, val, setup, hashes = artifacts(cache, "cuda")
    lock = json.loads((original / "run.json").read_text())
    if lock != {**hashes, "device": "cuda", "torch": str(torch.__version__),
                 "sources": {name: digest(Path(__file__).with_name(name)) for name in lock["sources"]}}:
        raise ValueError("Formal source protocol or cached data changed")
    for directory in ("weights", "traces", "receipts"):
        (output / directory).mkdir(parents=True, exist_ok=True)
    seed = PLAN["seed"]
    warm = original / "warm" / f"{seed}.pt"
    warm_sha = digest(warm)
    prior_control = json.loads((original / "receipts" / f"{PLAN['matched_control']}.json").read_text())
    if warm_sha != prior_control["warm_sha256"]:
        raise ValueError("Incorrect shared warmup")
    pending = missing_targets(report)
    (output / "protocol.json").write_text(json.dumps(dict(
        source_lock=lock, seed=seed, order_seed=seed+1103, warm_sha256=warm_sha,
        warm_steps=PLAN["warmup"], updates=PLAN["formal_updates"], scheduled=pending),
        indent=2) + "\n")
    print("missing formal targets:", pending, flush=True)
    torch.manual_seed(seed)
    model = PositionCorrector(*setup).cuda()
    targets = target_cache(model, fit)
    for letter, value in pending:
        objective = OBJECTIVES[letter]
        name = f"full.{seed}.{objective}.fixed.{value:g}"
        if known(output, name):
            continue
        print("starting", name, flush=True)
        state = torch.load(warm, map_location="cuda")
        model.load_state_dict(state["model"])
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                      lr=P["lr"], weight_decay=P["weight_decay"])
        optimizer.load_state_dict(state["optimizer"])
        # Fixed refers to the actual additive multiplier. Keep the full formal
        # budget and clipping policy used by the calibrated formal runs.
        steps = PLAN["formal_updates"]
        trace, validation, records = optimize(model, optimizer, fit, val, targets, seed,
                                               objective, value, None, steps, "fixed", None)
        save_run(output, model, trace, dict(
            id=name, position=letter, arm=objective, phase="full", mode="fixed",
            seed=seed, **{"lambda": value}, rho=None, planned_steps=steps,
            validation_mse=validation, validation=records, warm_sha256=warm_sha,
            run_sha256=digest(original / "run.json")))
        print(name, len(trace), trace[-1]["status"], validation, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "original", "report", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    train(a.cache, a.original, a.report, a.output)


if __name__ == "__main__":
    main()
