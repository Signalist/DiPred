"""Evaluate new formal checkpoints at every registered historical test origin."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from research.structured_residual.core import SOURCE_PROTOCOL, configure
from .completion_data import table, write_table
from .evaluate import METRICS, moments, read_source
from .model import load_position
from .train import digest, known


@torch.inference_mode()
def score(run, cache, raw, report, output, device):
    configure()
    target = output / "formal"
    target.mkdir(parents=True, exist_ok=True)
    paths = sorted((run / "receipts").glob("*.json"))
    if not paths:
        raise ValueError("No completed formal sweeps")
    models, alphas = {}, {}
    for path in paths:
        receipt = json.loads(path.read_text())
        name = receipt["id"]
        if not known(run, name):
            raise ValueError(f"Unverified formal checkpoint {name}")
        models[name] = load_position(run / "weights" / (name + ".pt"), device)
        validation = receipt["validation"]
        alphas[name] = float(np.clip(np.mean(validation["a"], dtype=np.float64) /
                                     max(np.mean(validation["q"], dtype=np.float64), 1e-30), 0., 1.))
    previous = table(report / "statistics/test_by_track_lead_channel.csv.gz")
    control = {(r["file"], r["method"], r["channel"], int(r["lead"])): float(r["mse"])
               for r in previous if int(r["seed"]) == 42 and r["method"] in ("SimpleRes", "B.rho.0")}
    records = json.loads(SOURCE_PROTOCOL.read_text())["records"]["test"]
    cases = json.loads((report / "plot_data/manifest.json").read_text())["cases"]
    chosen = {(v["trajectory_id"], v["window_start"]): k for k, v in cases.items()}
    windows, rows = {}, []
    for record in records:
        file = record["file"]
        starts, bases, fields = read_source(record, cache, raw)
        offsets = torch.arange(20)
        scores = {name: [] for name in models}
        for ids, base in zip(starts.split(64), bases.split(64)):
            history = fields[:, ids[:, None] + offsets].transpose(0, 1).contiguous().to(device)
            base = base.to(device)
            # Inference is completed before indexing the evaluation targets.
            corrections = {name: model(history, base) for name, model in models.items()}
            truth = fields[:, ids[:, None] + offsets + 20].transpose(0, 1).contiguous().to(device)
            for name, correction in corrections.items():
                scores[name].append(moments(base, truth, correction, alphas[name]).cpu().numpy())
        for name, batches in scores.items():
            data = np.concatenate(batches)
            if data.shape != (len(starts), 2, 20, len(METRICS)) or not np.isfinite(data).all():
                raise ValueError(f"Illegal evaluation array {name}/{file}")
            for (trajectory, start), case in chosen.items():
                if trajectory == file:
                    windows.setdefault(case, {})[name] = data[start].tolist()
            mean = data.mean(0, dtype=np.float64)
            for index, channel in enumerate("uv"):
                for lead in range(1, 21):
                    row = dict(zip(METRICS, mean[index, lead-1]))
                    simple = control[file, "SimpleRes", channel, lead]
                    matched = control[file, "B.rho.0", channel, lead]
                    rows.append(dict(file=file, group=record["group"], aoa=record["aoa"],
                                     origins=len(starts), method=name, seed=42, lead=lead, channel=channel,
                                     **row, native_gain_pct=100*(1-row["mse"]/row["native"]),
                                     simple_gain_pct=100*(1-row["mse"]/simple),
                                     matched_gain_pct=100*(1-row["mse"]/matched),
                                     calibration_alpha=alphas[name]))
        print(file, len(starts), len(models), flush=True)
    write_table(target / "test_by_track_lead_channel.csv.gz", rows)
    path = target / "all_origin_receipt.json"
    path.write_text(json.dumps(dict(
        source_protocol_sha256=digest(SOURCE_PROTOCOL), tracks=len(records),
        metrics=list(METRICS), chosen_window_metrics=windows, device=device,
        weights_sha256={path.stem: json.loads(path.read_text())["weights_sha256"] for path in paths},
        inference_inputs=["history[origin:origin+20]", "frozen_backbone_prediction"],
        evaluation_targets="future[origin+20:origin+40]"), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "cache", "raw", "report", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--device", default="cuda")
    a = parser.parse_args()
    score(a.run, a.cache, a.raw, a.report, a.output, a.device)


if __name__ == "__main__":
    main()
