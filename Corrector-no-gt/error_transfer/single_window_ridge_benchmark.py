"""Time warm batch-one 20-to-20 releases on the same measured input."""
import argparse
from time import perf_counter

import pandas as pd
import torch

from flow import Native, fields, records
from .local_pulse_credit import Trajectory
from .reflected_residual_training import Reference
from .single_window_residual import FRAMES, load_one
from .single_window_ridge_forecast import load_probe
from .single_window_ridge_state import TAG
from .train_signed_field import R


@torch.inference_mode()
def run(lead=False, split=False, frame_spatial=False, flow_current=False, linear_decoder=False):
    native = Native()
    prefix = fields([dict(records("development")[0], start=0)], 0, FRAMES).cuda().contiguous()
    simple = load_one("wide_simple", 42, tag=TAG)
    readouts = {"ordered": load_probe("ordered")}
    flow_current = flow_current or linear_decoder
    if lead or split or frame_spatial or flow_current:
        readouts["lead_ordered"] = load_probe("lead_ordered")
    if split or frame_spatial or flow_current:
        readouts["split_ordered"] = load_probe("split_ordered")
    if frame_spatial or flow_current:
        readouts["frame_spatial"] = load_probe("frame_spatial")
    if flow_current:
        readouts["flow_current"] = load_probe("flow_current")
    base = Reference(None)
    names = ("no_corrector", "wide_simple", *readouts)
    if linear_decoder:
        from .single_window_stage_linear_release import LinearStageRelease

        stage = LinearStageRelease()
        names = (*names, "linear_decoder")
    rows = []
    with Trajectory(native) as trace:
        for step in range(-5, 25):
            # Rotate the first timing slot so no arm consistently follows an idle interval.
            for j in range(len(names)):
                arm = names[(j + step) % len(names)]
                model = simple if arm == "wide_simple" else base
                torch.cuda.synchronize()
                started = perf_counter()
                if arm == "linear_decoder":
                    trace.stages.clear()
                    result = stage.forecast(native, prefix)
                    assert trace.stages == [99, 66, 33, 0]
                else:
                    result, raw = trace.issue(model, model.prepare(prefix), prefix, 0)
                    if arm in readouts:
                        result = raw + readouts[arm].correction(native, prefix, raw)
                torch.cuda.synchronize()
                if step >= 0:
                    rows.append(dict(repeat=step, arm=arm, ms=1000*(perf_counter()-started),
                                     device=torch.cuda.get_device_name(), frames=FRAMES))
                assert result.shape[2] == FRAMES
        assert trace.calls == 30*len(names)*4
    table = pd.DataFrame(rows)
    reports = {"split_ordered": "single_window_split_state", "lead_ordered": "single_window_lead_state",
               "frame_spatial": "single_window_transport_tangent",
               "flow_current": "single_window_condition_transport"}
    tag = "single_window_stage_linear" if linear_decoder else reports.get(next(reversed(readouts)), TAG)
    table.to_csv(R / f"{tag}_runtime.csv", index=False)
    print(table.groupby("arm").ms.median().round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--lead", action="store_true")
    version.add_argument("--split", action="store_true")
    version.add_argument("--frame-spatial", action="store_true")
    version.add_argument("--flow-current", action="store_true")
    version.add_argument("--linear-decoder", action="store_true")
    args = parser.parse_args()
    run(args.lead, args.split, args.frame_spatial, args.flow_current, args.linear_decoder)
