"""Empirical CRPS on common member counts. Full-field samplers project to the same signed queries."""

import json
import time
import numpy as np
import pandas as pd
import torch
from state_data import Native
from fit_state import device
from context_net import predict
from fit import center
from forecast import Forecast
from queries import averages, field_factors, deviations, rms, PAIRS
from law import field
from evaluate import build, finish
from data import OUT, ROLES, data, jsonout


def empirical(meta, y, draws, name, n):
    a = draws[:n].double().cpu().numpy()
    y = y.cpu().numpy()
    d = build(meta, y, a.mean(0), a.std(0), name).assign(members=n)
    for label, v in zip(
        ("q05", "q50", "q95"), np.quantile(a, [0.05, 0.5, 0.95], axis=0)
    ):
        d[label] = v.ravel()
    ordered = np.sort(a, axis=0)
    ranks = np.arange(1, n + 1).reshape(-1, 1, 1, 1) * 2 - n - 1
    d["crps"] = (abs(a - y[None]).mean(0) - (ranks * ordered).mean(0) / n).ravel()
    return finish(d.dropna())


class Sampler:
    def __init__(self, p, kind, original=False):
        self.kind = kind
        if kind != "independent":
            cy, tx = field_factors(p, kind, original)

            # Residual-moment factors are PSD up to roundoff. Numerical floor is below 1e-8 variance.
            def root(mat):
                eig, v = torch.linalg.eigh(mat)
                assert eig.min() > -1e-5
                return (v * eig.clamp_min(0).sqrt()) @ v.T

            self.a, self.b = [root(v).float() for v in (cy, tx)]
        self.gamma = 0.0 if original else 0.05

    def draw(self, s, n, rng):
        noise = torch.randn(n, len(s), 64, 1280, device=s.device, generator=rng)
        if self.kind != "independent":
            noise = self.a @ noise @ self.b.T
            if self.gamma:
                noise = (1 - self.gamma) ** 0.5 * noise + self.gamma**0.5 * torch.randn(
                    noise.shape, device=s.device, generator=rng
                )
        return s * field(noise)


@torch.inference_mode()
def main():
    device()
    model = Forecast()
    native = Native()
    lock = json.loads((OUT / "lock.json").read_text())
    m, src = lock["center"], lock["scale"]
    samplers = {
        (tag, k): Sampler(p, k, original=False)
        for tag, p in [("M3", model.p[m, "held"]), ("legacy", model.old)]
        for k in ("independent", "separable", "joint")
    }
    # Include the original paired shrinkage rule for direct comparison with the old empirical central task.
    samplers["original", "joint"] = Sampler(model.old, "joint", True)
    costs = []
    for role in ROLES:
        d = data(role)
        raw = data(role, True)
        assert raw["rows"] == d["rows"]
        tables = []
        t = time.perf_counter()
        for j in range(0, len(d["rows"]), 2):
            ix = slice(j, j + 2)
            meta = pd.DataFrame(d["rows"][ix]).assign(split=role)
            b, x = raw["b"][ix].cuda(), raw["x"][ix].cuda()
            truth = averages(raw["y"][ix].cuda().double())
            v = d["base"][ix].cuda()
            z = d["z"][ix].cuda()
            assert torch.allclose(native(x), b, atol=2e-6)
            s = predict(model.net, z, "risk").clamp_min(0.0002) * model.p[m, src]["cal"]
            sig = predict(model.old_net, z, "risk").clamp_min(0.0002) * model.old["cal"]
            mu = averages(
                (v + center(z, model.coef) if m == "adjusted" else v).double()
            )
            old = averages(v.double())
            h = (x - native.mean) / native.std
            draws = []
            for k in range(4):
                out = (
                    native.net.rollout(
                        h.repeat(8, 1, 1, 1, 1), seed=200000 + j * 4 + k, sign=1
                    )
                    * native.std
                    + native.mean
                )
                draws.append(averages(out.reshape(8, *x.shape).double()))
            native_q = torch.cat(draws)
            for n in [4, 32]:
                tables.append(empirical(meta, truth, native_q, "native", n))
            for (tag, k), sampler in samplers.items():
                rng = torch.Generator(device="cuda").manual_seed(2502 + j)
                scale, mean = (s, mu) if tag == "M3" else (sig, old)
                draws = (
                    torch.cat(
                        [
                            averages(sampler.draw(scale, 16, rng).double())
                            for _ in range(8)
                        ]
                    )
                    + mean
                )
                for n in [4, 32, 128]:
                    tables.append(empirical(meta, truth, draws, tag + "_" + k, n))
            # The direct six-dimensional model defines six means and their signed differences.
            rng = torch.Generator(device="cuda").manual_seed(2502 + j)
            cov = torch.tensor(
                lock["direct"]["corr"], device="cuda", dtype=torch.float64
            )
            f = torch.tensor(
                lock["direct"]["factor"], device="cuda", dtype=torch.float64
            )
            white = torch.randn(
                128, len(s), 2, 6, 1, device="cuda", generator=rng, dtype=torch.float64
            )
            six = (torch.linalg.cholesky(cov) @ white).squeeze(-1) * rms(s)[
                ..., :6
            ] * f + mu[..., :6]
            missing = torch.full_like(six[..., :2], float("nan"))
            direct = torch.cat(
                [six, missing]
                + [(six[..., a] - six[..., b]).unsqueeze(-1) for a, b in PAIRS],
                -1,
            )
            for n in [4, 32, 128]:
                tables.append(empirical(meta, truth, direct, "M3_six", n))
        pd.concat(tables).to_csv(
            OUT / f"members-{role}.csv.gz", index=False, float_format="%.12g"
        )
        costs.append(
            dict(
                role=role,
                windows=len(d["rows"]),
                seconds=time.perf_counter() - t,
                native_random_paths=32 * len(d["rows"]),
                native_zero_audit_paths=len(d["rows"]),
            )
        )
        print(costs[-1], flush=True)
    pd.DataFrame(costs).to_csv(OUT / "member-cost.csv", index=False)


if __name__ == "__main__":
    main()
