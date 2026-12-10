"""One base-matched point screen. The published strong-base arms use this exact training design."""

import time
import numpy as np
import pandas as pd
import torch
from common import legal, UNIT
from point import Local, ROOT as PRIOR
from fit_state import device, probability
from scales import energies, BANDS
from data import OUT, data, ROLES, jsonout, competitive_simple


def simple_inputs(raw):
    raw["simple"] = competitive_simple(raw["x"], raw["b"])
    return legal(raw["x"], raw["b"], raw["simple"]), raw["y"] - raw["simple"]


def train():
    tr = data("fit", True)
    va = data("source_selection", True)
    z, e = [x.cuda() for x in simple_inputs(tr)]
    x, y = [v.cuda() for v in simple_inputs(va)]
    p = torch.tensor(probability(va["rows"]), dtype=x.dtype, device=x.device)
    order = np.random.default_rng(42).choice(
        len(z), (1500, 8), p=probability(tr["rows"])
    )
    trace = []
    for arm in ["unrestricted", "difference"]:
        start = time.perf_counter()
        torch.manual_seed(42)
        m = Local(arm).cuda()
        opt = torch.optim.AdamW(m.parameters(), lr=0.001)
        best = float("inf")
        for j in range(1501):
            rec = dict(arm=arm, step=j, seconds=time.perf_counter() - start)
            if j % 75 == 0:
                with torch.no_grad():
                    curve = p @ ((torch.cat([m(v) for v in x.split(8)]) - y) ** 2).mean(
                        (1, 3, 4)
                    )
                    val = curve.mean().item()
                    rec.update(
                        val=val, first=float(curve[0]), late=float(curve[-5:].mean())
                    )
                    if val < best:
                        best = val
                        torch.save(
                            dict(weights=m.state_dict(), step=j),
                            OUT / f"simple-{arm}.pt",
                        )
            if j < 1500:
                ids = order[j]
                loss = ((m(z[ids]) - e[ids]) / UNIT).square().mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2)
                opt.step()
                rec["loss"] = loss.item() * UNIT**2
            trace.append(rec)
    pd.DataFrame(trace).to_csv(OUT / "point-training.csv.gz", index=False)


@torch.inference_mode()
def evaluate(role):
    raw = data(role, True)
    d = data(role)
    assert raw["rows"] == d["rows"]
    raw["simple"] = competitive_simple(raw["x"], raw["b"])
    y = raw["y"].cuda()
    rows = []
    bands = []
    for base in ("simple", "strong", "native", "linear"):
        pred = (
            d["base"] if base == "strong" else raw["b" if base == "native" else base]
        ).cuda()
        e = y - pred
        z = legal(raw["x"].cuda(), raw["b"].cuda(), pred)
        if base == "strong":
            torch.testing.assert_close(z, d["z"].cuda(), rtol=1e-5, atol=1e-5)
        for arm in (
            ["base", "unrestricted", "difference"]
            if base in ("simple", "strong")
            else ["base"]
        ):
            if arm == "base":
                delta = torch.zeros_like(e)
            else:
                m = Local(arm).cuda()
                path = (
                    OUT / f"simple-{arm}.pt"
                    if base == "simple"
                    else PRIOR / f"{arm}.pt"
                )
                m.load_state_dict(torch.load(path)["weights"])
                delta = torch.cat([m(v) for v in z.split(8)])
            residual = (e - delta).double()
            means = residual.mean(2, keepdim=True)
            l = residual.square().mean((1, 3, 4))
            dyn = (residual - means).square().mean((1, 3, 4))
            for j, r in enumerate(raw["rows"]):
                for k in range(20):
                    rows.append(
                        dict(
                            **r,
                            split=role,
                            base=base,
                            arm=arm,
                            lead=k + 1,
                            mse=float(l[j, k]),
                            mean=float(means[j].square().mean()),
                            dynamic=float(dyn[j, k]),
                        )
                    )
            if arm != "base":
                spec = (
                    torch.cat(
                        [energies(a, b) for a, b in zip(e.split(8), delta.split(8))]
                    )
                    .cpu()
                    .numpy()
                )
                for r, item in zip(raw["rows"], spec):
                    for i, lead in enumerate(item):
                        for band, (energy, power, dot) in zip(BANDS, lead):
                            bands.append(
                                dict(
                                    **r,
                                    split=role,
                                    base=base,
                                    arm=arm,
                                    lead=i + 1,
                                    band=band,
                                    base_energy=energy,
                                    output_energy=power,
                                    direction=2 * dot,
                                    net=2 * dot - power,
                                )
                            )
    return pd.DataFrame(rows), pd.DataFrame(bands)


def main():
    device()
    train()
    source, srcbands = evaluate("source_selection")
    f = (
        source.groupby(["file", "base", "arm"])
        .mse.mean()
        .groupby(["base", "arm"])
        .mean()
    )
    promote = bool(
        f["simple", "difference"]
        < 0.99
        * min(
            f["simple", "base"],
            f["strong", "base"],
            f["linear", "base"],
            f["simple", "unrestricted"],
        )
    )
    jsonout(
        "point-gate.json",
        dict(source_gain_gate=promote, values={"/".join(k): v for k, v in f.items()}),
    )
    tables = [source]
    bands = [srcbands]
    for role in ROLES[1:]:
        x, b = evaluate(role)
        tables.append(x)
        bands.append(b)
    pd.concat(tables).to_csv(OUT / "point-windows.csv.gz", index=False)
    pd.concat(bands).to_csv(OUT / "point-bands.csv.gz", index=False)
    print("source screen", f.mul(1e6).round(3).to_dict(), promote)


if __name__ == "__main__":
    main()
