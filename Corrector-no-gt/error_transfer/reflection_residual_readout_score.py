"""Score autonomous rollouts and equal-energy parity interventions in one fitted readout."""

import argparse
import json

import pandas as pd
import torch

from flow import Native
from .conditional_window_score import timing_rows
from .data import Episodes, groups
from .local_pulse_credit import Trajectory
from .parent_innovation_denoising_score import gain_difference
from .reflected_residual_training import final as external, score
from .reflection_residual_readout import ARMS, FRAMES, R, TAG, trained
from .transport_split_score import METRICS, PULSES, measurements

MODES = ("physical", "scalar_matched", "single_matched", "reverse_time", "off")
AXES = (1,2,3,4)


def autonomous(native, dev, seed):
    budgets, data = [], []
    load = lambda arm, last=False: trained(native, seed, arm, last)
    for arm in (*ARMS, "simple", "parent", "no_corrector", "formal"):
        model, ledger = external(native, seed, arm) if arm in ("no_corrector", "formal") else load(arm)
        budgets.append(ledger)
        actions = ("selected", "fixed") if arm not in ("no_corrector", "formal", "parent") else ("selected",)
        normal = score(native, dev, model, seed, arm).assign(checkpoint="selected")
        data.append(normal.assign(weight=ledger.get("sha256", ledger.get("weight_sha256"))))
        if "fixed" in actions:
            if ledger["selected"]==ledger["steps"]:
                data.append(data[-1].assign(checkpoint="fixed"))
            else:
                frozen, last = load(arm, True)
                data.append(score(native, dev, frozen, seed, arm).assign(checkpoint="fixed", weight=last["sha256"]))
    table = pd.concat(data, ignore_index=True)
    table.to_csv(R/f"{TAG}_{seed}_parts.csv.gz", index=False)
    budget = pd.DataFrame(budgets)
    matching = budget[budget.arm.isin((*ARMS, "simple"))]
    assert matching.calls.nunique()==matching.steps.nunique()==matching.schedule.nunique()==1
    assert matching[matching.arm.isin(ARMS)].parameters.nunique()==1
    (R/f"{TAG}_{seed}_budget.json").write_text(json.dumps(budgets, indent=2)+"\n")
    columns = ["mse", "within", "lag1", "lag4"]
    by_file = table.groupby(["checkpoint", "lo", "hi", "arm", "condition", "file"])[columns].mean()
    by_re = by_file.groupby(level=[0,1,2,3,4]).mean()
    by_re.to_csv(R/f"{TAG}_{seed}_per_re.csv")
    all_pairs = []
    for (step, lo, hi), rows in table.groupby(["checkpoint", "lo", "hi"]):
        for metric in columns:
            matrix = rows.groupby(["condition", "file", "arm"])[metric].mean().unstack()
            compare = [("physical_ordered", arm) for arm in matrix if arm!="physical_ordered"]
            compare.extend((("plain_ordered", "plain_independent"),
                            ("physical_independent", "plain_independent")))
            for arm, control in compare:
                paired = gain_difference((-matrix).assign(field_energy=matrix[control]), arm, control)
                all_pairs.append(dict(seed=seed, checkpoint=step, lo=lo, hi=hi, metric=metric, arm=arm,
                                      control=control, **paired))
            difference = pd.DataFrame(dict(physical=matrix.physical_independent-matrix.physical_ordered,
                                           plain=matrix.plain_independent-matrix.plain_ordered,
                                           field_energy=matrix.simple))
            paired = gain_difference(difference, "physical", "plain")
            all_pairs.append(dict(seed=seed, checkpoint=step, lo=lo, hi=hi, metric=metric,
                                  arm="reflection_frame_interaction", control="plain", **paired))
    results = pd.DataFrame(all_pairs)
    results.to_csv(R/f"{TAG}_{seed}_paired.csv", index=False)
    print(results.query('lo==21 and hi==200 and metric=="mse"').round(6).to_string(index=False), flush=True)


def magnitude(field):
    return field.square().mean(AXES, keepdim=True).sqrt()


def matched(field, reference):
    return field*(magnitude(reference)/magnitude(field).clamp_min(1.e-12))


@torch.inference_mode()
def intervention(native, dev, seed):
    model, ledger = trained(native, seed, "physical_ordered", last=True)
    cases = dev.cases(200, "dev")
    rows = []
    with Trajectory(native) as trace:
        for batch in groups(cases, 4):
            trajectory = dev.load(batch, 200)
            prefix = trajectory[:, :, :FRAMES].contiguous()
            ctx = model.prepare(prefix)
            many = model.prepare(prefix.repeat(len(MODES),1,1,1,1))
            unit = ctx[0][1]
            h = prefix
            for t in range(0, 200, FRAMES):
                if t not in PULSES:
                    h, _ = trace.issue(model, ctx, h, t)
                    continue
                trace.stages.clear()
                raw, a, b, x = model.parts(native, ctx, h, t)
                assert trace.stages==[99,66,33,0]
                original = model.readout(x)
                physical = original*unit
                factor = (physical, matched(model.readout(x,"scalar"),original)*unit,
                          matched(model.readout(x,"plain"),original)*unit, physical.flip(2), torch.zeros_like(physical))
                output = [(raw+a+(b+datum)).contiguous() for datum in factor]
                following, _ = trace.issue(model, many, torch.cat(output), t+FRAMES)
                before, after = trajectory[:, :, t+FRAMES:t+2*FRAMES], trajectory[:, :, t+2*FRAMES:t+3*FRAMES]
                for arm, v, child, extra in zip(MODES, output, following.split(len(batch)), factor):
                    values = torch.cat((measurements(v,before), measurements(child,after),
                                        magnitude(extra).flatten(1), magnitude(extra-physical).flatten(1)), dim=1)
                    cols = tuple(f"{at}_{kind}" for at in ("current", "next") for kind in METRICS)
                    for case, metrics in zip(batch,values.tolist()):
                        rows.append(dict(seed=seed, file=case["file"], condition=case["re"], origin=case["start"], t=t,
                                         arm=arm, **dict(zip((*cols,"rms","difference_rms"),metrics))))
                h = output[0]
        assert trace.calls==len(cases)*4*(10+len(PULSES)*len(MODES))
    data = pd.DataFrame(rows)
    data.to_csv(R/f"{TAG}_{seed}_probe_files.csv.gz", index=False)
    result = []
    for scope, sub in [("all", data), *data.groupby("t")]:
        for metric in ("current_mse", "next_mse", "current_four_frame_mse", "next_four_frame_mse"):
            value = sub.groupby(["condition", "file", "arm"])[metric].mean().unstack()
            for control in MODES[1:]:
                paired = gain_difference((-value).assign(field_energy=value[control]), "physical", control)
                result.append(dict(seed=seed, scope=scope, metric=metric, arm="physical", control=control, **paired))
    metadata = dict(seed=seed, cases=len(cases), sample_denoiser_calls=trace.calls,
                    weight=ledger["sha256"], interventions=MODES)
    (R/f"{TAG}_{seed}_probe_budget.json").write_text(json.dumps(metadata, indent=2)+"\n")
    report = pd.DataFrame(result)
    report.to_csv(R/f"{TAG}_{seed}_probe_paired.csv", index=False)
    print(report.query('scope=="all"').round(6).to_string(index=False), flush=True)


def runtime(native, dev, seed):
    active = {}
    for arm in (*ARMS, "simple", "parent"):
        head, ledger = trained(native, seed, arm)
        active[arm] = (head, ledger["sha256"], ledger["size"])
    prefix = dev.load(dev.cases(200,"dev")[:1],0).contiguous()
    timing = timing_rows(native, seed, active, prefix)
    timing.to_csv(R/f"{TAG}_{seed}_runtime.csv", index=False)
    print(timing.groupby("arm")[["h200_ms","extra_peak_mib","params","checkpoint_bytes"]].median()
          .round(5).to_string(), flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    native = Native()
    dev = Episodes("dipred", "dev")
    autonomous(native, dev, args.seed)
    intervention(native, dev, args.seed)
    runtime(native, dev, args.seed)
