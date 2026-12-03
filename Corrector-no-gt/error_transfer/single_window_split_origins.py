"""Check the frozen split and prior readouts at distinct 20-to-20 archive origins."""
import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import ROOT
from .foil_archive import part
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .single_window_lead_state import load_lead, weight_file
from .single_window_residual import FRAMES, checkpoint, load_one, measures, predict_cached
from .single_window_ridge_forecast import load_probe
from .single_window_ridge_state import TAG as RIDGE
from .single_window_ridge_transfer import PREVIOUS, PROSPECTIVE, SEEDS, digest
from .single_window_split_state import ARMS, load_split, path_for, predictions
from .single_window_split_transfer import paired
from .train_signed_field import R

TAG = "single_window_split_origins"
LOCK = R / f"{TAG}_registration.json"


def specification():
    panels = (("external_archive_shifted", PREVIOUS, "cases"), ("separate_foil_shifted", PROSPECTIVE, "rows"))
    registered = []
    for cohort, panel, key in panels:
        for row in json.loads(panel.read_text())[key]:
            available = (row["dims"][0]-1)//row["stride"]+1
            last_start = available-2*FRAMES
            starts = [last_start//3, 2*last_start//3]
            assert starts[0] >= 2*FRAMES and starts[1]-starts[0] >= 2*FRAMES
            registered.extend({**row, "start": start, "dataset": cohort} for start in starts)
    paths = dict(comparison_weights())
    paths.update({arm: path_for(arm) for arm in ARMS})
    return dict(
        backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), code=sha(Path(__file__)), frames=FRAMES,
        weights={arm: sha(path) for arm, path in paths.items()},
        panels={panel.name: sha(panel) for _, panel, _ in panels}, cases=registered,
        scope="One-third and two-thirds of each feasible measured trajectory. Identifiers are shared "
              "with the first-window foil panels. This checks within-file robustness across origins.",
    )


def comparison_weights():
    yield "lead_ordered", weight_file("lead_ordered")
    yield "shared_ordered", ROOT / "weights" / f"{RIDGE}_ordered.pt"
    for seed in SEEDS:
        yield f"simple_{seed}", checkpoint("simple", seed)
        yield f"wide_simple_{seed}", checkpoint("wide_simple", seed, RIDGE)


@torch.inference_mode()
def score():
    registered = json.loads(LOCK.read_text())
    assert registered == specification()
    native = Native()
    nets = {arm: load_split(arm) for arm in ARMS}
    lead = load_lead("lead_ordered")
    shared = load_probe("ordered")
    simple = {seed: {"simple": load_one("simple", seed), "wide_simple": load_one("wide_simple", seed, tag=RIDGE)}
              for seed in SEEDS}
    output, inputs, calls = [], [], 0
    for row in registered["cases"]:
        data = part(row, row["start"], 2*FRAMES)
        history, target = data[:, :, :FRAMES].contiguous(), data[:, :, FRAMES:]
        meta = dict(dataset=row["dataset"], condition=row["re"], file=row["file"], origin=row["start"])
        inputs.append(dict(**meta, prefix=digest(history), future=digest(target)))
        with Trajectory(native) as trace:
            raw, _ = trace.issue(Reference(None), None, history, 0)
        assert trace.calls == 4
        calls += trace.calls
        forecasts = {**predictions(native, history, raw, nets), "no_corrector": raw,
                     "lead_ordered": raw+lead.correction(native, history, raw),
                     "shared_ordered": raw+shared.correction(native, history, raw)}
        for seed, models in simple.items():
            for arm, model in models.items():
                forecast = predict_cached(model, native, history, raw)
                output.append(dict(**meta, seed=seed, arm=arm, **{k:v.item() for k,v in measures(forecast, target).items()}))
        for arm, forecast in forecasts.items():
            output.append(dict(**meta, seed=0, arm=arm, **{k:v.item() for k,v in measures(forecast, target).items()}))
    result = pd.DataFrame(output)
    path = R / f"{TAG}_windows.csv.gz"
    result.to_csv(path, index=False)
    report = paired(result)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(registration=sha(LOCK), output=sha(path), denoiser_calls=calls, inputs=inputs), indent=2)+"\n")
    print(report.query('metric in ["mse", "lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("freeze", "score"))
    if parser.parse_args().task == "freeze":
        with LOCK.open("x") as file:
            json.dump(specification(), file, indent=2)
            file.write("\n")
        print("registration", sha(LOCK), flush=True)
    else:
        score()
