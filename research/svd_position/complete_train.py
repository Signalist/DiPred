"""Continue only missing formal runs from the original warmed optimizer."""
import argparse
import json
from pathlib import Path

import torch

from .train import P, PositionCorrector, artifacts, configure, digest, known, optimize
from .train import publish_json, save_run, target_cache

PLAN = json.loads(Path(__file__).with_name("completion_protocol.json").read_text())


def run_id(objective, rho):
    return f"full.{PLAN['seed']}.{objective}.rho.{rho:g}"


def train(cache, original, output):
    configure()
    fit, val, setup, hashes = artifacts(cache, "cuda")
    original_lock = json.loads((original / "run.json").read_text())
    actual = {**hashes, "device": "cuda", "torch": str(torch.__version__),
              "sources": {name: digest(Path(__file__).with_name(name))
                          for name in original_lock["sources"]}}
    if actual != original_lock:
        raise ValueError("Original data, software or objective sources changed")
    for folder in ("weights", "traces", "receipts"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    seed = PLAN["seed"]
    warm = original / "warm" / f"{seed}.pt"
    if not known(original, PLAN["matched_control"]):
        raise ValueError("The matched control is missing")
    warm_sha = digest(warm)
    control = json.loads((original / "receipts" / f"{PLAN['matched_control']}.json").read_text())
    if control["warm_sha256"] != warm_sha:
        raise ValueError("Common warmup differs from the matched control")
    publish_json(output / "protocol_receipt.json", dict(
        **actual, warm_sha256=warm_sha, original_run_sha256=digest(original / "run.json"),
        completion_protocol_sha256=digest(Path(__file__).with_name("completion_protocol.json")),
        launcher_sha256=digest(Path(__file__)),
        order_seed=seed + 1103, optimizer="AdamW restored from shared warmup", **PLAN))
    torch.manual_seed(seed)
    model = PositionCorrector(*setup).cuda()
    targets = target_cache(model, fit)
    for letter, settings in PLAN["positions"].items():
        arm = settings["objective"]
        cal_path = original / "calibration" / f"{seed}.{arm}.json"
        calibration = json.loads(cal_path.read_text())
        if calibration["warm_sha256"] != warm_sha:
            raise ValueError(f"Calibration warmup changed for {arm}")
        for rho in settings["rho"]:
            name = run_id(arm, rho)
            if known(original, name) or known(output, name):
                print("verified reuse", name, flush=True)
                continue
            initial = torch.load(warm, map_location="cuda")
            model.load_state_dict(initial["model"])
            opt = torch.optim.AdamW([x for x in model.parameters() if x.requires_grad],
                                    lr=P["lr"], weight_decay=P["weight_decay"])
            opt.load_state_dict(initial["optimizer"])
            weight = rho * calibration["multiplier"]
            print("starting", name, weight, flush=True)
            steps = PLAN["formal_updates"]
            trace, score, records = optimize(model, opt, fit, val, targets, seed,
                                             arm, weight, rho, steps, "rho", None)
            if len(trace) != steps or any(row["status"] != "ok" for row in trace):
                raise ValueError(f"Incomplete formal training: {name}")
            save_run(output, model, trace, dict(
                id=name, position=letter, seed=seed, arm=arm, mode="rho", rho=rho,
                **{"lambda": weight}, planned_steps=steps, validation_mse=score,
                validation=records, warm_sha256=warm_sha, run_sha256=digest(original / "run.json"),
                calibration_sha256=digest(cal_path)))
            print("completed", name, score, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("cache", "original", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    train(args.cache, args.original, args.output)


if __name__ == "__main__":
    main()
