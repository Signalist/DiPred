"""Deployment entry point. Accepts observed velocities and calls DiPred once."""

import argparse
from time import perf_counter

import pandas as pd
import torch

from build_issue import load, short_forecasts
from issue_hindcast import Issue as FrozenIssue
from issue_cylinder_state import TIMES
from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import read_json, write
from prefix_model import ARMS, AdaptHead, PrefixVelocity, context
from train_prefix import HERE, OUT, anchor_fields, configure


def restore(seed, selected=ARMS):
    folder = OUT / str(seed)
    freeze = read_json(folder / "freeze.json")
    assert digest(folder / "lock.json") == freeze["lock"]
    assert digest(folder / "prefix.json") == freeze["prefix"]
    prefix = PrefixVelocity().cuda().eval()
    location = folder / "prefix.pt"
    assert digest(location) == read_json(folder / "prefix.json")["products"][location.name]
    prefix.load_state_dict(torch.load(location, map_location="cpu", weights_only=True))
    heads = {}
    for arm in selected:
        receipt = folder / arm / "receipt.json"
        assert digest(receipt) == freeze["arms"][arm]
        location = folder / arm / f"step{freeze['step']}.pt"
        assert digest(location) == read_json(receipt)["products"][location.name]
        model = AdaptHead().cuda().eval()
        model.load_state_dict(torch.load(location, map_location="cpu", weights_only=True))
        heads[arm] = model
    return prefix, heads


class Issue:
    def __init__(self, seed=42, arm="one_step"):
        if arm not in ARMS:
            raise ValueError(f"unknown adaptation arm {arm}")
        self.shared = FrozenIssue(seed)
        self.prefix, heads = restore(seed, (arm,))
        self.head = heads[arm]
        self.arm = arm

    @torch.inference_mode()
    def readout(self, x, a, h, b, rate, past=None):
        rates = x.new_full((len(x),), rate)
        if past is None:
            past = short_forecasts(x, self.shared.native.old.helper).cuda()
        blends = [self.shared.blend[r] for r in (1, 2)]
        q, raw, direction, _, frozen = anchor_fields(x, a, h, b, rates, past, blends,
                                                        self.shared.heads["observed"])
        fields, suffix = context(self.prefix, x, frozen, rates, (self.arm,))
        value, _ = self.head(torch.cat((q, fields[self.arm]), 1), torch.cat((raw, suffix), 2), frozen, direction)
        return value

    @torch.inference_mode()
    def __call__(self, x, rate):
        if rate not in (1, 2):
            raise ValueError("expected registered sampling rate code 1 or 2")
        return self.readout(x, *self.shared.prepare(x, rate), rate)


def audit(seed):
    engine = Issue(seed)
    archive, idx = load("registered_replay", past_only=True)
    log = []
    frozen = archive["anchors"][seed]
    for rate, group in idx.groupby("rate"):
        for j in group.index[~group.file.duplicated()][:2]:
            x = archive["x"][j:j+1].cuda().contiguous()
            native = archive["references"]["native"][j:j+1].cuda()
            a, h = (frozen[k][j:j+1].cuda() for k in ("A", "H"))
            past = archive["past_issues"][j:j+1].cuda()
            expected = engine.readout(x, a, h, native, int(rate), past)
            # An unrelated standalone calibration cannot change subsequent predictions.
            engine.readout(x.flip(-1), a, h, native, int(rate), past)
            reset = engine.readout(x, a, h, native, int(rate), past)
            assert torch.equal(expected, reset)
            torch.cuda.synchronize()
            t0 = perf_counter()
            shared = engine.shared.prepare(x, int(rate))
            torch.cuda.synchronize()
            t1 = perf_counter()
            observed = engine.readout(x, *shared, int(rate))
            torch.cuda.synchronize()
            t2 = perf_counter()
            assert engine.shared.native.steps == TIMES and engine.shared.history.engine.steps == []
            drift = observed - expected
            rms = drift.square().mean().sqrt().item()
            assert rms < 0.001 and drift.abs().max().item() < 0.006
            log.append(dict(file=idx.file.iloc[j], origin=idx.origin.iloc[j], rate=rate,
                            anchor_ms=(t1-t0)*1000, readout_ms=(t2-t1)*1000,
                            rms=rms, max_diff=drift.abs().max().item(),
                            native_steps=list(TIMES), history_steps=0))
    path = HERE / "online.csv"
    table = pd.DataFrame(log)
    table.to_csv(path, index=False)
    write(HERE / "online_receipt.json", dict(code=digest(HERE / "issue_prefix_adapt.py"), csv=digest(path), windows=len(table),
                                            native_denoises=4*len(table), prefix_parameters=sum(
                                                p.numel() for p in engine.prefix.parameters()),
                                            outer_parameters=sum(p.numel() for p in engine.head.parameters()),
                                            independent_confirmation_opened=0))
    print(table[["anchor_ms", "readout_ms", "rms"]].median().to_string(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    configure()
    audit(p.parse_args().seed)
