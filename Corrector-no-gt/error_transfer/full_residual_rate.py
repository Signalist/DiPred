"""Rescale time bins in measured source sequences before rolling the frozen backbone."""
from collections import Counter
import numpy as np
import torch


def sample_cases(ds, rng, batch):
    counts = Counter(row["re"] for row in ds.rows)
    mass = np.array([1/counts[row["re"]] for row in ds.rows])
    selected = rng.choice(len(ds.rows), batch, p=mass/mass.sum())
    # Half of source episodes retain the original acquisition rate.
    rates = rng.choice([3,4,4,5], batch)
    rows = []
    for idx, quarters in zip(selected, rates):
        row = ds.rows[idx]
        last = row["frames"] - 55*max(4,int(quarters))
        start = 4*int(rng.integers(last//4+1))
        rows.append(dict(row, start=start, quarters=int(quarters)))
    return rows


def rebin(field, quarters):
    if quarters not in (3,4,5):
        raise ValueError(quarters)
    n_raw = field.size(2)
    if n_raw % (5*quarters):
        raise ValueError("expected whole physical windows")
    if quarters == 4:
        return field
    # Exact overlap of finite time bins. Every set of 20 output frames draws
    # on a disjoint set of 15 or 25 observations, including at the prefix boundary.
    ticks = torch.arange(4*n_raw//quarters, device=field.device)*quarters
    left = ticks//4
    left_ticks = (4-ticks%4).clamp(max=quarters)
    right = (left+1).clamp(max=n_raw-1)
    f = (quarters-left_ticks).to(field.dtype)[None,None,:,None,None]/quarters
    return torch.lerp(field.index_select(2,left),field.index_select(2,right),f)


def load_measured(ds, rows, horizon, mode):
    if mode == "matched":
        return ds.load(rows,horizon)
    if mode not in ("timing","coupled"):
        raise ValueError(mode)
    size = horizon + 20
    result = torch.empty(len(rows),2,size,32,64,device="cuda")
    for quarters in sorted({r["quarters"] for r in rows}):
        ids = [i for i,r in enumerate(rows) if r["quarters"]==quarters]
        source = ds.load([rows[i] for i in ids], size*quarters//4-20)
        values = rebin(source, quarters)
        if mode == "coupled":
            values = values*(quarters/4.)
        result[ids] = values
    return result
