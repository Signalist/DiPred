"""One fixed 20→20 issue from observations, with analytic regional forecasts."""

import argparse
import json
import numpy as np
import torch
from common import legal
from fit_state import device, restored, WEIGHTS
from state_data import Native, acquire, unpack, UNIT
from context_net import ContextNet, predict
from fit import center
from data import OUT
from queries import averages, field_factors, deviations, direct_deviations, NAMES
from members import Sampler


class RegionalForecast:
    def __init__(self, arm="separable"):
        device()
        self.arm = arm
        self.native = Native()
        self.direct = restored("direct_long", 42)
        self.norm = torch.load(WEIGHTS / "normalization.pt", map_location="cuda")
        self.lock = json.loads((OUT / "lock.json").read_text())
        m, src = self.lock["center"], self.lock["scale"]
        ck = torch.load(OUT / "heads.pt", map_location="cuda")
        self.coef = ck["coef"]
        self.risk = ContextNet("Lwide").cuda().eval()
        self.risk.load_state_dict(ck["risk"])
        self.p = torch.load(OUT / f"{m}-held.pt", map_location="cuda")
        self.cal = torch.load(OUT / f"{m}-{src}.pt", map_location="cuda")["cal"]
        for key, tag in [("direct", "factor"), ("direct_corr", "corr")]:
            self.p[key] = torch.tensor(
                self.lock["direct"][tag], dtype=torch.float64, device="cuda"
            )
        if arm in ("separable", "joint"):
            self.factors = field_factors(self.p, arm)
        self.sampler = None

    def base(self, x):
        b, f, _, calls = acquire(self.native, x.contiguous())
        v = b + UNIT * unpack(
            self.direct((f - self.norm["mean"]) / self.norm["scale"])[0]
        )
        return legal(x, b, v), v, calls

    def projection(self, s):
        if self.arm == "independent":
            return deviations(s)
        if self.arm in ("separable", "joint"):
            return deviations(s, *self.factors, 0.05)
        return direct_deviations(s, self.p, self.arm)

    @torch.inference_mode()
    def issue(self, x, members=0, seed=42):
        if x.ndim != 5 or x.shape[1:] != (2, 20, 32, 64):
            raise ValueError("Expected [N,2,20,32,64]")
        z, v, calls = self.base(x)
        mean = v + center(z, self.coef) if self.lock["center"] == "adjusted" else v
        s = predict(self.risk, z, "risk").clamp_min(0.0002) * self.cal
        mu = averages(mean.double())
        sd = self.projection(s)
        out = dict(
            point=mean,
            mean=mu,
            sd=sd,
            q05=mu - 1.64485362695147 * sd,
            q50=mu,
            q95=mu + 1.64485362695147 * sd,
        )
        if members:
            if self.arm not in ("separable", "joint", "independent"):
                raise ValueError("Full fields require a field model")
            if self.sampler is None:
                self.sampler = Sampler(self.p, self.arm)
            rng = torch.Generator(device=x.device).manual_seed(seed)
            out["fields"] = mean + self.sampler.draw(s, members, rng)
        assert calls == 4 * len(x)
        return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("observations")
    a.add_argument("output")
    a.add_argument(
        "--arm",
        choices=["independent", "separable", "joint", "shared", "task", "six"],
        default="separable",
    )
    a.add_argument("--members", type=int, default=0)
    args = a.parse_args()
    x = torch.as_tensor(
        np.load(args.observations, allow_pickle=False),
        device="cuda",
        dtype=torch.float32,
    )
    out = RegionalForecast(args.arm).issue(x if x.ndim == 5 else x[None], args.members)
    np.savez_compressed(
        args.output,
        query=np.array(NAMES),
        **{k: v.cpu().numpy() for k, v in out.items()},
    )
