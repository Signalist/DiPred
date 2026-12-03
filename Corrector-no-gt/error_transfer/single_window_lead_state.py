"""Allow selected patch features to have smoothly lead-dependent output weights."""
import argparse
import json
import math
from pathlib import Path

import pandas as pd
import torch

from flow import CHECKPOINT, PROTOCOL, Native, sha
from .data import Episodes, ROOT
from .full_residual_train import atomic_save
from .local_pulse_credit import Trajectory
from .patch_coefficient_state import SIZE
from .reflected_residual_training import Reference
from .signed_field_recurrence import UNIT
from .single_window_residual import BATCH, FRAMES, collect, measures, origins, stratum_weights, summarize
from .single_window_ridge_forecast import load_probe
from .single_window_ridge_state import (
    DENSE_STARTS, LAMBDA, OUTPUT, TAG as STOCK, WIDTH, PatchRidge, features, loss_bank, moments, reconstruction,
)
from .train_signed_field import R, partitions

TAG = "single_window_lead_state"
ARMS = ("lead_ordered", "lead_unordered", "lead_framewise", "scrambled_lead")
PAIRS = (("lead_ordered", "shared_ordered"), ("lead_ordered", "lead_unordered"),
         ("lead_ordered", "lead_framewise"), ("lead_ordered", "scrambled_lead"),
         ("lead_ordered", "edited_lead"), ("lead_ordered", "no_corrector"),
         ("lead_ordered", "wide_simple"), ("lead_ordered", "simple"),
         ("lead_framewise", "wide_simple"), ("shared_ordered", "wide_simple"))


def make_basis(device):
    position = torch.arange(SIZE, device=device, dtype=torch.float32) + .5
    frequency = torch.arange(SIZE, device=device, dtype=torch.float32)[:, None]
    dct = torch.cos(math.pi/SIZE * frequency * position)
    dct = dct / dct.norm(dim=1, keepdim=True)
    order = sorted(((i, j) for i in range(SIZE) for j in range(SIZE)), key=lambda p: (sum(p), p))
    patch = torch.stack([(dct[i, :, None]*dct[j, None, :]).flatten() for i, j in order[:8]], dim=1)
    plus = torch.block_diag(patch[:, :4], patch[:, :4])
    common = torch.block_diag(patch, patch)
    lead = torch.arange(FRAMES, device=device, dtype=torch.float32) + .5
    temporal = torch.stack([torch.cos(math.pi/FRAMES * mode * lead) for mode in (1, 2)], dim=1)
    rng = torch.Generator(device="cpu").manual_seed(110)
    shuffle = torch.randperm(FRAMES, generator=rng).to(device)
    return common, plus, temporal, shuffle


def modulate(x, basis, scrambled=False):
    common, low, phase, shuffle = basis
    if scrambled:
        phase = phase[shuffle]
    lag, tendency = x[..., 4*OUTPUT:6*OUTPUT].split(OUTPUT, dim=-1)
    parts = [x[..., :4*OUTPUT]]
    for signal in (lag, tendency):
        expanded = signal @ low
        parts.extend((signal @ common, expanded*phase[:, 0, None, None], expanded*phase[:, 1, None, None]))
    parts.append(x[..., 6*OUTPUT:])
    return torch.cat(parts, dim=-1)


class LeadRidge(PatchRidge):
    def __init__(self, center, standard, weight, bias, arm):
        super().__init__(center, standard, weight, bias, "ordered" if arm == "scrambled_lead" else arm[5:])
        self.basis = make_basis(weight.device)
        self.scrambled = arm == "scrambled_lead"

    def design(self, native, prefix, raw, _):
        return modulate(features(native, prefix, raw, self.mode), self.basis, self.scrambled)

    def correction(self, native, prefix, raw, scrambled=None):
        reordered = self.scrambled if scrambled is None else scrambled
        x = modulate(features(native, prefix, raw, self.mode), self.basis, reordered)
        return UNIT * reconstruction(((x-self.center)/self.standard) @ self.weight + self.bias)


def weight_file(arm):
    return ROOT / "weights" / f"{TAG}_{arm}.pt"


def load_lead(arm):
    value = torch.load(weight_file(arm), map_location="cuda")
    assert value["arm"] == arm and value["backbone"] == sha(CHECKPOINT)
    return LeadRidge(value["center"], value["standard"], value["weight"], value["bias"], arm)


def audit():
    basis = make_basis("cpu")
    torch.testing.assert_close(basis[0].T @ basis[0], torch.eye(16), atol=1.e-6, rtol=0.)
    torch.testing.assert_close(basis[1].T @ basis[1], torch.eye(8), atol=1.e-6, rtol=0.)
    x = torch.ones(1, FRAMES, 128, WIDTH)
    correct, shuffled = (modulate(x, basis, flag) for flag in (False, True))
    assert correct.shape == shuffled.shape == x.shape
    assert (correct - shuffled).abs().max() > 0
    torch.testing.assert_close(correct[..., :4*OUTPUT], shuffled[..., :4*OUTPUT], atol=0., rtol=0.)


def fit(native, panels):
    fit_rows, fit_fields = panels["fit"]
    held_rows, held_fields = panels["source_selection"]
    weights = stratum_weights(fit_rows)
    report = []
    for arm in ARMS:
        basis = make_basis("cuda")
        mode = "ordered" if arm == "scrambled_lead" else arm[5:]

        def mapped(native, h, b, _):
            return modulate(features(native, h, b, mode), basis, arm == "scrambled_lead")

        gram, cross, center, scale, bias = moments(native, fit_fields, weights, mode, feature_builder=mapped)
        eye = torch.eye(WIDTH, device=gram.device, dtype=gram.dtype)
        models = [LeadRidge(center.float(), scale.float(), torch.linalg.solve(gram+penalty*eye, cross).float(),
                            bias.float(), arm) for penalty in LAMBDA]
        values = loss_bank(native, models, held_fields, held_rows, feature_builder=mapped)
        chosen = int(values.argmin())
        best = models[chosen]
        atomic_save(dict(arm=arm, backbone=sha(CHECKPOINT), penalty=LAMBDA[chosen],
                         center=best.center.cpu(), standard=best.standard.cpu(),
                         weight=best.weight.cpu(), bias=best.bias.cpu()), weight_file(arm))
        report.extend(dict(arm=arm, penalty=p, mse=float(v), selected=i==chosen)
                      for i, (p, v) in enumerate(zip(LAMBDA, values)))
        print(arm, LAMBDA[chosen], float(values[chosen]), flush=True)
    pd.DataFrame(report).to_csv(R / f"{TAG}_selection.csv", index=False)


@torch.inference_mode()
def score(native, panels):
    nets = {arm: load_lead(arm) for arm in ARMS}
    shared = load_probe("ordered")
    reports = []
    for cohort, (rows, tensors) in panels.items():
        meta = pd.DataFrame(rows)[["re", "file", "start"]].rename(columns={"re": "condition", "start": "origin"})
        fields = tensors.cuda()
        for arm in (*ARMS, "edited_lead", "shared_ordered"):
            result = []
            for h, b, y in fields.split(BATCH, dim=1):
                if arm == "shared_ordered":
                    correction = shared.correction(native, h, b)
                elif arm == "edited_lead":
                    correction = nets["lead_ordered"].correction(native, h, b, scrambled=True)
                else:
                    correction = nets[arm].correction(native, h, b)
                result.append(pd.DataFrame({k:v.cpu().numpy() for k,v in measures(b+correction, y).items()}))
            reports.append(pd.concat((meta, pd.concat(result, ignore_index=True)), axis=1)
                           .assign(dataset=cohort, arm=arm, seed=0))
    h, stored, _ = panels["development"][1][:, :BATCH].cuda().contiguous()
    with Trajectory(native) as trace:
        native_field, _ = trace.issue(Reference(None), None, h, 0)
    expected = stored + nets["lead_ordered"].correction(native, h, stored)
    actual = native_field + nets["lead_ordered"].correction(native, h, native_field)
    assert trace.calls == 4*len(h)
    torch.testing.assert_close(expected, actual, atol=1.e-7, rtol=0.)
    return pd.concat(reports, ignore_index=True), (actual-expected).abs().max().item()


def run():
    audit()
    native = Native()
    source, held = partitions(Episodes("dipred", "fit"))
    datasets = {"fit": (source, DENSE_STARTS), "source_selection": (held, 4),
                "development": (Episodes("dipred", "dev"), 4), "historical": (Episodes("dipred", "test"), 4)}
    baseline = R / f"{STOCK}_verification.json"
    previous = json.loads(baseline.read_text())
    panels, counts = {}, {}
    for role, (dataset, count) in datasets.items():
        rows = origins(dataset, count)
        assert [[r["file"], r["start"]] for r in rows] == previous["starts"][role]
        payload, counts[role] = collect(native, dataset, rows)
        panels[role] = (rows, payload)
        print(role, len(rows), counts[role], flush=True)
    fit(native, panels)
    del panels["fit"]
    windows, replay = score(native, panels)
    old_table = R / f"{STOCK}_windows.csv.gz"
    assert previous["output"] == sha(old_table)
    reference = pd.read_csv(old_table).query('arm in ["wide_simple","simple","no_corrector"]')
    complete = pd.concat((windows, reference), ignore_index=True)
    path = R / f"{TAG}_windows.csv.gz"
    complete.to_csv(path, index=False)
    report = summarize(complete, PAIRS)
    report.to_csv(R / f"{TAG}_paired.csv", index=False)
    (R / f"{TAG}_verification.json").write_text(json.dumps(
        dict(backbone=sha(CHECKPOINT), protocol=sha(PROTOCOL), baseline=sha(baseline), code=sha(Path(__file__)),
             frames=FRAMES, parameters=(WIDTH+1)*OUTPUT, calls_per_forecast=4, frozen_field_calls=counts,
             replay_max_error=replay, output=sha(path), weights={a:sha(weight_file(a)) for a in ARMS}), indent=2) + "\n")
    print(report.query('metric in ["mse","lag4"]').round(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    run()
