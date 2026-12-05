"""Train on complete source conditions and independently estimate scale and spatial factors."""

import time
import numpy as np
import pandas as pd
import torch
from common import UNIT
from context_net import ContextNet, predict
from fit_state import device, probability
from law import matrix, corr
from data import OUT, CACHE, CONFIG, data, split, groups, jsonout
from queries import rms, averages


def features(z):
    h, v, cor = z[:, 2:].reshape(-1, 3, 2, 20, 32, 64).unbind(1)
    last = h[:, :, -1:].expand_as(v)
    return torch.stack(
        (
            torch.ones_like(v),
            v,
            last,
            v - last,
            cor,
            v - torch.cat([last[:, :, :1], v[:, :, :-1]], 2),
        ),
        dim=-1,
    )


def center(z, coef):
    return UNIT * (features(z) * coef[None, :, :, None, None, :]).sum(-1)


def fit_center(z, e, files):
    gs = cs = 0.0
    for f in files:
        g = c = 0.0
        for ix in np.array_split(f, max(1, int(np.ceil(len(f) / 8)))):
            x = features(z[ix]).double()
            y = e[ix].double() / UNIT
            g += torch.einsum("ncthwi,ncthwj->ctij", x, x)
            c += torch.einsum("ncthwi,ncthw->cti", x, y)
        gs += g / (len(f) * 2048 * len(files))
        cs += c / (len(f) * 2048 * len(files))
    return (
        torch.linalg.solve(
            gs + 0.01 * torch.eye(gs.size(-1), device=z.device), cs.unsqueeze(-1)
        )
        .squeeze(-1)
        .float()
    )


def params(e, s, files):
    def avg(v):
        return torch.stack([v[f].mean(0) for f in files]).mean(0)

    cal = avg((e / s).square().mean((-1, -2))).sqrt()[None, :, :, None, None]
    calibrated = s * cal
    norm = e / calibrated
    u = averages(e)[..., :6] / rms(calibrated)[..., :6]
    mom = avg(u.double().unsqueeze(-1) * u.double().unsqueeze(-2))
    factors = mom.diagonal(dim1=-2, dim2=-1).sqrt()
    direct = mom / (factors.unsqueeze(-1) * factors.unsqueeze(-2))
    stat = {}
    for f in files:
        x = norm[f]
        mats = {"cy": matrix(x), "tx": matrix(x).transpose(1, 2)}
        mats.update(
            {
                k: x.movedim(i + 1, 1).reshape(len(x), x.shape[i + 1], -1)
                for i, k in enumerate("ctyx")
            }
        )
        for k, m in mats.items():
            m = m.double()
            v = (m @ m.transpose(1, 2)).mean(0) / (m.size(-1) * len(files))
            stat[k] = stat.get(k, 0.0) + v
    out = {k: corr(v).cpu() for k, v in stat.items()}
    out.update(
        cal=cal.cpu(),
        direct=factors.cpu(),
        direct_corr=(0.95 * direct + 0.05 * torch.eye(6, device=s.device)).cpu(),
    )
    return out


def main():
    device()
    t = time.perf_counter()
    d = data("fit")
    mask = split(d["rows"])
    inside = groups(d["rows"], ~mask)
    held = groups(d["rows"], mask)
    z = d["z"].cuda()
    e = d["e"].cuda()
    coef = fit_center(z, e, inside)
    torch.manual_seed(42)
    net = ContextNet("Lwide").cuda()
    optim = torch.optim.AdamW(net.parameters(), lr=0.001, weight_decay=0.0001)
    ids = np.flatnonzero(~mask)
    p = probability([d["rows"][i] for i in ids])
    order = np.random.default_rng(42).choice(ids, (1800, 8), p=p)
    logs = []
    for step, ix in enumerate(order, 1):
        forecast = predict(net, z[ix], "risk")
        loss = ((forecast - e[ix].abs()) / UNIT).square().mean()
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2)
        optim.step()
        logs.append(
            dict(step=step, loss=float(loss) * UNIT**2, seconds=time.perf_counter() - t)
        )
    torch.save(
        dict(coef=coef.cpu(), risk={k: v.cpu() for k, v in net.state_dict().items()}),
        OUT / "heads.pt",
    )
    pd.DataFrame(logs).to_csv(OUT / "scale-training.csv.gz", index=False)
    with torch.inference_mode():
        s = torch.cat([predict(net, x, "risk").clamp_min(0.0002) for x in z.split(8)])
        off = torch.cat([center(x, coef) for x in z.split(8)])
        for name, resid in [("base", e), ("adjusted", e - off)]:
            for src, f in [("inside", inside), ("held", held)]:
                tick = time.perf_counter()
                torch.save(params(resid, s, f), OUT / f"{name}-{src}.pt")
                print(
                    name,
                    src,
                    len(f),
                    "calibration seconds",
                    time.perf_counter() - tick,
                    flush=True,
                )
    jsonout(
        "fit.json",
        dict(
            head_fit=sorted(
                {r["file"] for i, r in enumerate(d["rows"]) if not mask[i]}
            ),
            calibration=sorted({r["file"] for i, r in enumerate(d["rows"]) if mask[i]}),
            seconds=time.perf_counter() - t,
            scale_seconds=logs[-1]["seconds"],
            peak_cuda_bytes=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    main()
