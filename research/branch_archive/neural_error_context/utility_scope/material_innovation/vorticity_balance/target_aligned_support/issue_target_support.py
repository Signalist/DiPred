"""Legal end-to-end inference for the deployment-aligned support head."""

import argparse
from time import perf_counter
from pathlib import Path

import pandas as pd
import torch

from build_issue import load, short_forecasts
from issue_cylinder_state import TIMES
from issue_hindcast import Issue as FrozenIssue
from kinematics_data import digest
from motion_controls import SEEDS
from run_innovations import read_json, write
from target_support_model import ARMS, SupportHead, support_states
from train_target_support import HERE, OUT, FrozenForecast, configure


def restore(seed, arms=ARMS):
    root = OUT/str(seed)
    receipt = read_json(root/"freeze.json")
    assert digest(root/"lock.json") == receipt["lock"]
    heads = {}
    for arm in arms:
        d = root/arm
        assert digest(d/"receipt.json") == receipt["arms"][arm]
        filename = "step%d.pt" % receipt["checkpoint"]
        assert digest(d/filename) == read_json(d/"receipt.json")["products"][filename]
        model = SupportHead().cuda().eval()
        model.load_state_dict(torch.load(d/filename, map_location="cpu", weights_only=True))
        heads[arm] = model
    return heads


class Issue:
    def __init__(self, seed=42, arm="signed"):
        if arm not in ARMS:
            raise ValueError(f"unknown support arm {arm}")
        self.upstream = FrozenIssue(seed)
        self.frozen = FrozenForecast(seed)
        self.head = restore(seed, (arm,))[arm]
        self.arm = arm

    @torch.inference_mode()
    def readout(self, x, a, h, b, rate, past=None):
        if past is None:
            past = short_forecasts(x, self.upstream.native.old.helper).cuda()
        rates = x.new_full((len(x),), rate)
        q, raw, point, direction, state = self.frozen.from_issued(x, a, h, b, rates, past, (self.arm,))
        return self.head(q, torch.cat((raw, state[self.arm]), 2), point, direction)[0]

    def prepare(self, x, rate):
        # The frozen spatial proposal differentiates finite differences internally.
        with torch.inference_mode(False), torch.enable_grad():
            values = x.clone() if x.is_inference() else x
            return self.upstream.prepare(values, rate)

    def __call__(self, x, rate):
        if rate not in (1, 2):
            raise ValueError("expected sampling rate code 1 or 2")
        return self.readout(x, *self.prepare(x, rate), rate)


@torch.no_grad()
def audit(seed, arm):
    engine = Issue(seed, arm)
    archive, index = load("registered_replay", past_only=True)
    reports = []
    clip = archive["x"][:2].cuda()
    rates = clip.new_tensor(index.rate.iloc[:2].to_numpy())
    states = support_states(engine.frozen.prefix, clip, rates)
    g = states["signed"].sinh().unflatten(2, (2, 8))
    moved = states["mispaired"].sinh().unflatten(2, (2, 8))
    torch.testing.assert_close(g.norm(dim=3), moved.norm(dim=3), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(g.abs().flatten(2, 3), states["absolute"].sinh(), rtol=1e-5, atol=1e-6)
    changed = clip.clone()
    changed[:, :, 16:] = -changed[:, :, 16:]
    earlier = support_states(engine.frozen.prefix, changed, rates)
    for k in ARMS:
        assert torch.equal(earlier[k][:,:8], states[k][:,:8])
        assert not torch.equal(earlier[k][:,8:], states[k][:,8:])
    for rate, t in index.groupby("rate"):
        for i in t.index[~t.file.duplicated()][:2]:
            x = archive["x"][i:i+1].cuda().contiguous()
            native = archive["references"]["native"][i:i+1].cuda()
            prior = archive["past_issues"][i:i+1].cuda()
            a, h = (archive["anchors"][seed][k][i:i+1].cuda() for k in ("A", "H"))
            expected = engine.readout(x, a, h, native, int(rate), prior)
            engine.readout(x.flip(-2), a, h, native, int(rate), prior)
            assert torch.equal(expected, engine.readout(x, a, h, native, int(rate), prior))
            torch.cuda.synchronize()
            start = perf_counter()
            issued = engine.prepare(x, int(rate))
            torch.cuda.synchronize()
            midway = perf_counter()
            actual = engine.readout(x, *issued, int(rate))
            torch.cuda.synchronize()
            finish = perf_counter()
            assert engine.upstream.native.steps == TIMES
            assert engine.upstream.history.engine.steps == []
            error = actual-expected
            rms = error.square().mean().sqrt().item()
            assert rms < 0.001 and error.abs().max().item() < 0.006
            reports.append(dict(seed=seed,arm=arm,file=index.file.iloc[i],origin=index.origin.iloc[i],rate=rate,
                                old_stack_ms=(midway-start)*1000,readout_ms=(finish-midway)*1000,
                                rms=rms,max_abs_diff=error.abs().max().item(),native_steps=list(TIMES)))
    path = HERE/"online.csv"
    table = pd.DataFrame(reports)
    table.to_csv(path,index=False)
    write(HERE/"online_receipt.json",dict(code=digest(HERE/Path(__file__).name),csv=digest(path),
          freeze=digest(OUT/str(seed)/"freeze.json"),native_windows=len(table),native_denoises=4*len(table),
          support_causal_windows=2,state_norm_preserved=True,window_reset=True,independent_confirmation_opened=0))
    print(table[["old_stack_ms","readout_ms","rms"]].median().to_string(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,choices=SEEDS,default=42)
    parser.add_argument("--arm",choices=ARMS,default="signed")
    args=parser.parse_args()
    configure()
    audit(args.seed,args.arm)
