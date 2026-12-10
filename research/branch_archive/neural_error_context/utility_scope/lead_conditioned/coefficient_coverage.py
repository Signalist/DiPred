"""Quantify source-conditioned retrieval separately from deployable forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from clock_data import hat
from fit_leads import data
from fit_probe import targets
from kinematics_data import device, digest
from lead_data import HERE
from readout_data import frozen_state


DOMAIN = "numerical_cylinder"


def subcohort(pack, frame):
    ix = np.flatnonzero(frame.domain.eq(DOMAIN))
    return {k: p[ix] for k, p in pack.items()}, frame.iloc[ix].reset_index(drop=True)


def bounded_coefficients(pack, nodes):
    g0, g1, g2 = pack["gram"].double().unbind(-1)
    gram = torch.stack((g0, g1, g1, g2), -1).unflatten(-1, (2, 2))
    kernel = torch.einsum("ti,tj,ntxyab->nxyaibj", nodes, nodes, gram).flatten(-4, -3).flatten(-2)
    signal = torch.einsum("ti,ntxya->nxyai", nodes, pack["target"].double()).flatten(-2)[..., None]
    step = torch.linalg.eigvalsh(kernel)[..., -1, None, None].clamp_min(1e-12).reciprocal()
    bound = pack["scale"].double()[..., None, None]
    alpha = torch.zeros_like(signal)
    for _ in range(180):
        alpha = (alpha - step * (kernel @ alpha - signal)).clamp(-bound, bound)
    return (alpha / bound.clamp_min(1e-12)).squeeze(-1).float()


def predict(pack, alpha, nodes):
    alpha = alpha.reshape(*alpha.shape[:-1], 2, 3) * pack["scale"][..., None, None]
    z = torch.einsum("ti,nxyai->ntxya", nodes.float(), alpha)
    a, b = z.unbind(-1)
    g0, g1, g2 = pack["gram"].unbind(-1)
    size = (g0 * a.square() + 2 * g1 * a * b + g2 * b.square()).mean((2, 3))
    dot = (z * pack["target"]).sum(-1).mean((2, 3))
    return pack["risk"] + size - 2 * dot, size, dot


def describe(pack, label):
    seen = pack["full"][..., :43]
    if label == "observed_only":
        return seen
    query = pack["local"].movedim(1, -2).flatten(-2)
    return torch.cat((pack["full"], query), -1)


def lookup(x, y, coefficients):
    width = x.shape[-1]
    x, y = (a.flatten(1, 2).transpose(0, 1) for a in (x, y))
    mean = x.mean(1, keepdim=True)
    sd = x.std(1, unbiased=False, keepdim=True).clamp_min(.05)
    ex, ey = (((a - mean) / sd).clamp(-6, 6).contiguous() for a in (x, y))
    distance, index = (torch.cdist(ey, ex) / width ** .5).topk(8, largest=False)
    coeff = coefficients.flatten(1, 2).transpose(0, 1)
    tile = torch.arange(len(coeff), device=coeff.device)[:, None, None]
    z = coeff[tile, index].mean(dim=2).transpose(0, 1).unflatten(1, (4, 8))
    return z, distance.mean((0, 2)), index


def regimes(frame):
    high = targets(frame, "cylinder_high")
    keys = sorted(set(frame.loc[~high, "file"]),
                  key=lambda f: hashlib.sha256(f"coefficient-analogue/{f}".encode()).hexdigest())
    removed = keys[:frame.loc[high, "file"].nunique()]
    keep = ~frame.file.isin(removed).to_numpy()
    assert keep.sum() == (~high).sum()
    return {"all_source": np.ones(len(frame), dtype=bool), "exclude_high": ~high,
            "include_high_equal_count": keep}


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    frozen = frozen_state()
    pack, frame, source = data(("sim_fit",), frozen)
    query, listed, validation = data(("sim_validation",), frozen)
    train, f = subcohort(pack, frame)
    test, g = subcohort(query, listed)
    assert set(f.file).isdisjoint(g.file)
    kn = hat(torch.arange(1, 21, device="cuda", dtype=torch.float64) / 20)
    target = bounded_coefficients(train, kn)
    oracle = bounded_coefficients(test, kn)
    raw, neighbours = [], []

    def record(meta, subset, labels, z, distance):
        outputs = torch.stack(predict(subset, z, kn), -1).cpu().numpy()
        for item, block, d in zip(meta.to_dict("records"), outputs, distance):
            for lead, (risk, energy, align) in enumerate(block, 1):
                raw.append(dict(item, **labels, lead=lead, mse=risk, energy=energy,
                                alignment=align, neighbour_distance=d))

    for label, z in (("frozen", torch.zeros_like(oracle)), ("truth_knot_oracle", oracle)):
        record(g, test, dict(pool=label, features="reference"), z, np.full(len(g), np.nan))
    pools = regimes(f)
    for name, mask in pools.items():
        for modality in ("observed_only", "issued_leads"):
            x, y = describe(train, modality), describe(test, modality)
            for rate in (1, 2):
                ti = np.flatnonzero(mask & f.rate.eq(rate))
                vi = np.flatnonzero(g.rate.eq(rate))
                z, distance, indices = lookup(x[ti], y[vi], target[ti])
                batch = {k: v[vi] for k, v in test.items()}
                record(g.iloc[vi], batch, dict(pool=name, features=modality), z, distance.cpu().numpy())
                held_local = np.flatnonzero(targets(g.iloc[vi], "cylinder_high"))
                hits = indices[:, held_local].cpu().numpy()
                for tile, column, order in np.ndindex(hits.shape):
                    tr, va = f.iloc[ti[hits[tile, column, order]]], g.iloc[vi[held_local[column]]]
                    neighbours.append(dict(pool=name, features=modality, rate=rate, tile=tile, rank=order+1,
                                           train_file=tr.file, query_file=va.file,
                                           train_group=tr.group, query_group=va.group,
                                           train_origin=tr.origin, query_origin=va.origin))
    values = pd.DataFrame(raw)
    assert len(values) == len(g) * 20 * 8
    keys = ["file", "rate", "origin", "pool", "features"]
    assert values.groupby(keys).lead.size().eq(20).all()
    values.to_csv(HERE / "coefficient_coverage_leads.csv.gz", index=False)
    pd.DataFrame(neighbours).to_csv(HERE / "coefficient_neighbours.csv.gz", index=False)
    means = values.groupby(["domain", "file", "group", "rate", "pool", "features"])[
        ["mse", "energy", "alignment", "neighbour_distance"]].mean().reset_index()
    anchor = means[means.pool.eq("frozen")][["file", "rate", "mse"]].rename(columns={"mse": "prior"})
    means = means.merge(anchor, on=["file", "rate"], validate="many_to_one")
    means.to_csv(HERE / "coefficient_coverage_files.csv", index=False)
    held = means[targets(means, "cylinder_high")]
    summary = held.groupby(["rate", "pool", "features"])[
        ["mse", "prior", "energy", "alignment", "neighbour_distance"]].mean()
    summary["gain_pct"] = 100 * (1 - summary.mse / summary.prior)
    summary.to_csv(HERE / "coefficient_coverage_held.csv")
    (HERE / "coefficient_coverage_identity.json").write_text(json.dumps(dict(
        code=digest(Path(__file__)), training=source, validation=validation, native_calls=0,
        diagnostic_only=True, query_windows=len(g), pool_files={k: sorted(set(f.loc[v, "file"])) for k, v in pools.items()},
    ), indent=2) + "\n")
    print(summary.to_string())


if __name__ == "__main__":
    run()
