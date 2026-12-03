"""Test measured cross-domain wakes as training coverage for residual correction."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from complement.data import OUT as COMPLEMENT_OUT, records as wake_records, storage
from .conditional_window_corrector import plan_for
from .data import Episodes, ROOT
from .full_residual_train import atomic_save, validation
from .six_window_feedback import LEADS
from .temporal_difference_attention import model_for as initial

TAG = "mixed_wake_supervision"
R = ROOT / "results"
FRAMES = 20
SOURCE_STRIDE = 4
SOURCE_DT = .005
TRAIN_END = 2720
FIT_LATER_START = 2880
STEPS = 160
ARCHITECTURES = ("ordered", "fixed", "simple")
SOURCES = ("airfoil", "mixed")
ARMS = tuple(f"{architecture}_{source}" for architecture in ARCHITECTURES for source in SOURCES)


class WakeSource:
    def __init__(self):
        rows = [dict(row) for row in wake_records("station_fit")]
        meta = json.loads((COMPLEMENT_OUT / "data_station_fit.json").read_text())
        assert {r["file"] for r in rows} == {r["file"] for r in meta}
        assert all(r["kind"] == "real" and r["domain"] == "cylinder" for r in rows)
        assert all(abs(r["dt"] - SOURCE_DT) < 1.e-9 for r in meta)
        self.arrays = {r["file"]: np.load(storage(r), mmap_mode="r") for r in rows}
        assert all(z.shape[0] == 2 and z.shape[-2:] == (32, 64) and
                   z.shape[1] >= FIT_LATER_START + SOURCE_STRIDE * 220 for z in self.arrays.values())
        self.rows = rows

    def load(self, rows, horizon):
        size = SOURCE_STRIDE * (FRAMES + horizon)
        arrays = [self.arrays[r["file"]][:, r["start"]:r["start"]+size:SOURCE_STRIDE] for r in rows]
        assert all(z.shape[1] == FRAMES + horizon for z in arrays)
        return torch.as_tensor(np.stack(arrays), device="cuda")

    def later(self):
        return [dict(row, start=FIT_LATER_START) for row in self.rows]


def paths(seed, arm):
    tag = f"{TAG}_{seed}_{arm}"
    return ROOT / "weights" / f"{tag}.pt", ROOT / "weights" / f"{tag}_resume.pt", R / f"{tag}_curve.csv"


def draw_pairs(source, wake, seed):
    rng = np.random.default_rng(seed + 5619)
    result = []
    keys = []
    for i, (rows, burn) in enumerate(plan_for(source, seed)[:STEPS], 1):
        row = wake.rows[int(rng.integers(len(wake.rows)))]
        slot = int(rng.integers(len(rows)))
        count = SOURCE_STRIDE * FRAMES * (1 + burn + LEADS)
        start = SOURCE_STRIDE * int(rng.integers((TRAIN_END - count) // SOURCE_STRIDE + 1))
        assert start + count <= TRAIN_END < FIT_LATER_START
        result.append((rows, burn, slot, dict(row, start=start)))
        for j, old in enumerate(rows):
            keys.append(dict(step=i, burn=burn, slot=j, wing_file=old["file"],
                             wing_start=old["start"], wing_re=old["re"],
                             mixed_domain="cylinder" if j == slot else "airfoil",
                             mixed_file=row["file"] if j == slot else old["file"],
                             mixed_start=start if j == slot else old["start"],
                             mixed_re=row["re"] if j == slot else old["re"],
                             mixed_original_stride=SOURCE_STRIDE if j == slot else 1))
    manifest = R / f"{TAG}_{seed}_source_manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(keys[0]))
        writer.writeheader()
        writer.writerows(keys)
    return result, sha(manifest)


def initial_models(native, arm, seed):
    architecture, domain = arm.split("_", 1)
    assert architecture in ARCHITECTURES and domain in SOURCES
    model, meta = initial(native, seed, architecture)
    return model, meta["sha256"]


def tune(native, source, wake, dev, plan, fingerprint, seed, arm):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model, parent = initial_models(native, arm, seed)
    mixed = arm.endswith("_mixed")
    cfg = dict(seed=seed, arm=arm, parent=parent, params=sum(p.numel() for p in model.parameters()),
               steps=STEPS, unroll=LEADS, source_manifest=fingerprint, wake_stride=SOURCE_STRIDE,
               wake_dt=SOURCE_DT, cap=TRAIN_END, wake_later=FIT_LATER_START,
               backbone=sha(CHECKPOINT), code=sha(Path(__file__)))
    best, resume, curve_file = paths(seed, arm)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00045, weight_decay=1.e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, STEPS, eta_min=.00003)
    offset, calls, external_calls, elapsed, curve = 0, 0, 0, 0., []
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", weights_only=False)
        assert saved["config"] == cfg
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["rng"])
        torch.cuda.set_rng_state_all(saved["cuda_rng"])
        offset, calls, external_calls, elapsed, curve = (
            saved[k] for k in ("step", "calls", "external_calls", "seconds", "curve"))
    cases = dev.cases(200, "dev")

    def assess(step, recent):
        model.eval()
        scores = validation(model, native, dev, cases)
        wake_scores = validation(model, native, wake, wake.later())
        model.train()
        row = dict(step=step, calls=calls, external_calls=external_calls, **scores,
                   **{f"wake_{k}": v for k, v in wake_scores.items()}, **recent)
        curve.append(row)
        if scores["primary"] == min(r["primary"] for r in curve):
            atomic_save(dict(config=cfg, model=model.state_dict(), step=step), best)
        pd.DataFrame(curve).to_csv(curve_file, index=False)
        print(seed, arm, row, flush=True)

    if not curve:
        assess(0, {})
    samples = []
    tick = perf_counter()
    for step, (wing, burn, slot, source_row) in enumerate(plan[offset:], offset+1):
        horizon = FRAMES * (burn + LEADS)
        if mixed:
            original = source.load(wing[:slot] + wing[slot+1:], horizon)
            added = wake.load([source_row], horizon)
            truth = torch.cat((original[:slot], added, original[slot:]))
        else:
            truth = source.load(wing, horizon)
        h = truth[:, :, :FRAMES].contiguous()
        ctx = model.prepare(h)
        with torch.no_grad():
            for j in range(burn):
                raw, a, b = model.issue(native, ctx, h, FRAMES * j)
                h = (raw + a + b).contiguous()
        optimizer.zero_grad(set_to_none=True)
        terms = []
        for j in range(burn, burn + LEADS):
            raw, a, b = model.issue(native, ctx, h, FRAMES * j)
            h = (raw + a + b).contiguous()
            target = truth[:, :, FRAMES*(j+1):FRAMES*(j+2)]
            terms.append(((h-target) / ctx[1]).square().mean())
        total = torch.stack(terms).mean()
        total.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 2., error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        calls += 4 * len(wing) * (burn + LEADS)
        external_calls += 4 * (burn + LEADS) * int(mixed)
        samples.append(torch.stack((total.detach(), grad.detach())))
        if step % 80 == 0:
            elapsed += perf_counter() - tick
            recent = torch.stack(samples).mean(0).tolist()
            samples.clear()
            assess(step, dict(train_loss=recent[0], train_gradient=recent[1]))
            atomic_save(dict(config=cfg, model=model.state_dict(), optimizer=optimizer.state_dict(),
                             scheduler=scheduler.state_dict(), rng=torch.get_rng_state(),
                             cuda_rng=torch.cuda.get_rng_state_all(), step=step, calls=calls,
                             external_calls=external_calls, seconds=elapsed, curve=curve), resume)
            tick = perf_counter()


def trained(native, seed, arm, final=True):
    model, parent = initial_models(native, arm, seed)
    best, resume, _ = paths(seed, arm)
    state = torch.load(resume, map_location="cpu", weights_only=False)
    path = resume if final else best
    chosen = state if final else torch.load(path, map_location="cpu", weights_only=False)
    cfg = state["config"]
    assert state["step"] == STEPS and cfg == chosen["config"] and cfg["backbone"] == sha(CHECKPOINT)
    assert cfg["parent"] == parent and cfg["code"] == sha(Path(__file__))
    assert cfg["source_manifest"] == sha(R/f"{TAG}_{seed}_source_manifest.csv")
    model.load_state_dict(chosen["model"])
    return model.eval(), dict(seed=seed, arm=arm, step=chosen["step"], params=cfg["params"],
                              schedule=cfg["source_manifest"], calls=state["calls"],
                              external_calls=state["external_calls"], bytes=path.stat().st_size,
                              sha256=sha(path), part="terminal" if final else "selected")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    args = p.parse_args()
    native = Native()
    source, wake, dev = Episodes("dipred", "fit"), WakeSource(), Episodes("dipred", "dev")
    plan, identity = draw_pairs(source, wake, args.seed)
    for arm in args.arms:
        tune(native, source, wake, dev, plan, identity, args.seed, arm)
