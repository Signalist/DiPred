import json
import time
import numpy as np
import pandas as pd
import torch
from scipy.special import ndtr
from scipy.stats import kurtosis
from fit_state import device
from context_net import saved, predict
from law import ROOT as PRIOR
from data import OUT, CACHE, ROLES, data, split, groups, jsonout
from forecast import Forecast
from queries import averages, rms, NAMES


def direct_params(res, s, files):
    u = averages(res)[..., :6].double() / rms(s)[..., :6].double()
    cov = torch.stack(
        [(u[f].unsqueeze(-1) * u[f].unsqueeze(-2)).mean(0) for f in files]
    ).mean(0)
    factor = cov.diagonal(dim1=-2, dim2=-1).sqrt()
    corr = cov / (factor.unsqueeze(-1) * factor.unsqueeze(-2))
    return factor, 0.95 * corr + 0.05 * torch.eye(6, device=u.device)


def old_direct():
    p = torch.load(PRIOR / "law_all.pt", map_location="cuda")
    net = saved("risk", "Lwide", 42)
    d = data("fit")
    z = d["z"].cuda()
    s = (
        torch.cat([predict(net, x, "risk").clamp_min(0.0002) for x in z.split(8)])
        * p["cal"]
    )
    f, c = direct_params(d["e"].cuda(), s, groups(d["rows"], np.ones(len(z), bool)))
    assert abs(f[0, 3].item() - p["regional"].item()) < 1e-6
    # Parent factor files are immutable dependencies, store only new direct statistics plus lookup at load.
    p.update(direct=f, direct_corr=c)
    torch.save(
        {k: v.cpu() if torch.is_tensor(v) else v for k, v in p.items()},
        OUT / "legacy.pt",
    )


def finish(frame):
    e = frame.truth - frame.mu
    frame["bias"] = e
    frame["z"] = e / frame.sd.clip(lower=1e-15)
    for a in (0.05, 0.50, 0.95):
        tag = f"{round(a * 100):02d}"
        diff = frame.truth - frame["q" + tag]
        frame["pin" + tag] = np.maximum(a * diff, (a - 1) * diff)
    frame["lower"] = (frame.truth < frame.q05).astype(float)
    frame["upper"] = (frame.truth > frame.q95).astype(float)
    frame["cover"] = 1 - frame.lower - frame.upper
    frame["width"] = frame.q95 - frame.q05
    return frame


def build(meta, truth, m, s, name):
    n = len(meta)
    k = len(NAMES)
    df = meta.loc[meta.index.repeat(2 * k)].reset_index(drop=True)
    df["channel"] = np.tile(np.repeat(["u", "v"], k), n)
    df["query"] = np.tile(NAMES, 2 * n)
    df["arm"] = name
    for label, value in [("truth", truth), ("mu", m), ("sd", s)]:
        df[label] = value.reshape(-1)
    return df


def gaussian_frame(meta, truth, issued):
    records = []
    for name, (m, s) in issued.items():
        d = build(meta, truth, m.cpu().numpy(), s.cpu().numpy(), name).dropna()
        e = d.truth - d.mu
        z = e / d.sd
        d["crps"] = e * (2 * ndtr(z) - 1) + d.sd * (
            np.sqrt(2 / np.pi) * np.exp(-0.5 * z * z) - 1 / np.sqrt(np.pi)
        )
        for lab, a in [("05", -1.64485362695147), ("50", 0), ("95", 1.64485362695147)]:
            d["q" + lab] = d.mu + a * d.sd
        records.append(finish(d))
    return pd.concat(records, ignore_index=True)


def run(model, role, lock=None):
    d = data("fit" if role in ("inside", "calibration") else role)
    mask = split(d["rows"])
    ids = (
        np.flatnonzero(mask if role == "calibration" else ~mask)
        if role in ("inside", "calibration")
        else np.arange(len(mask))
    )
    pts = []
    tabs = []
    meta = pd.DataFrame(d["rows"]).assign(split=role)
    for ix in np.array_split(ids, int(np.ceil(len(ids) / 24))):
        v = d["base"][ix].cuda()
        z = d["z"][ix].cuda()
        issued, off = model.issue(z, v, lock)
        e = d["e"][ix].cuda()
        truth = averages((v + e).double()).cpu().numpy()
        tabs.append(gaussian_frame(meta.iloc[ix], truth, issued))
        for name, a in [("base", e), ("adjusted", e - off)]:
            pts.append(
                meta.iloc[ix].assign(
                    center=name,
                    mse=a.double().square().mean((1, 2, 3, 4)).cpu().numpy(),
                )
            )
    df = pd.concat(tabs)
    pt = pd.concat(pts)
    df.to_csv(OUT / f"gaussian-{role}.csv.gz", index=False, float_format="%.12g")
    pt.to_csv(OUT / f"center-point-{role}.csv", index=False)
    return df, pt


def primary(d):
    return (
        d[(d.channel == "u") & d["query"].isin(NAMES[:6])]
        .groupby(["file", "arm"])
        .crps.mean()
        .groupby("arm")
        .mean()
    )


def tail(d, arm):
    v = d[(d.arm == arm) & (d.channel == "u") & d["query"].isin(NAMES[:6])]
    g = v.groupby("file")
    return dict(
        kurtosis=float(g.z.apply(lambda x: kurtosis(x, bias=False)).mean()),
        imbalance=float(g.lower.mean().mean() - g.upper.mean().mean()),
    )


def fitlock(model, source, pt, cal):
    score = primary(source)
    mse = pt.groupby(["file", "center"]).mse.mean().groupby("center").mean()
    name = (
        "adjusted"
        if score["M1_refit"] < score["M0_sep"] and mse.adjusted <= mse.base
        else "base"
    )
    scale = min(("inside", "held"), key=lambda s: score[name + "_scale_" + s])
    lock = dict(
        center=name,
        scale=scale,
        correlation="held",
        source_point=mse.to_dict(),
        source_crps=score.to_dict(),
    )
    arm = name + "_both_held"
    a, b = tail(cal, arm), tail(source, arm)
    lock["shape_evidence"] = {"calibration": a, "source": b}
    lock["shape_gate"] = bool(
        all(abs(v["kurtosis"]) > 1 and abs(v["imbalance"]) > 0.05 for v in [a, b])
        and a["imbalance"] * b["imbalance"] > 0
    )
    from fit import center

    d = data("fit")
    mask = split(d["rows"])
    ids = np.flatnonzero(mask)
    z = d["z"][ids].cuda()
    res = d["e"][ids].cuda()
    if name == "adjusted":
        res -= torch.cat([center(x, model.coef) for x in z.split(12)])
    s = (
        torch.cat(
            [predict(model.net, x, "risk").clamp_min(0.0002) for x in z.split(12)]
        )
        * model.p[name, scale]["cal"]
    )
    f, c = direct_params(
        res, s, groups([d["rows"][i] for i in ids], np.ones(len(ids), bool))
    )
    lock["direct"] = dict(factor=f.tolist(), corr=c.tolist())
    jsonout("lock.json", lock)
    return lock


@torch.inference_mode()
def main(stage):
    device()
    if stage == "source":
        old_direct()
    model = Forecast()
    if stage == "source":
        src, pt = run(model, "source_selection")
        cal, _ = run(model, "calibration")
        lock = fitlock(model, src, pt, cal)
        print(
            "frozen",
            lock["center"],
            lock["scale"],
            lock["shape_evidence"],
            lock["shape_gate"],
            flush=True,
        )
        for role in ("inside", "calibration", "source_selection"):
            run(model, role, lock)
    else:
        lock = json.loads((OUT / "lock.json").read_text())
        for role in ROLES[1:]:
            d, _ = run(model, role, lock)
            print(role, primary(d).filter(like="M3_").mul(1000).to_dict(), flush=True)


if __name__ == "__main__":
    import sys

    main(sys.argv[1])
