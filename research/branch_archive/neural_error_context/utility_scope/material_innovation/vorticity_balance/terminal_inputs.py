"""Legal terminal packets and matched, real-window donor interventions."""

import numpy as np
import torch

from crosslead_hidden import model_inputs, direction_matched

SWAPS=("same_file_other_window","same_window_other_clock","same_boundary_other_file")


def order(rows, label, seed):
    """Build a bijection from the registered complete within-record clocks and windows."""
    rng=np.random.default_rng(seed)
    book=rows.reset_index(drop=True)
    if label==SWAPS[0]:
        keys=["file","rate"]
    elif label==SWAPS[1]:
        keys=["file","boundary"]
    elif label==SWAPS[2]:
        keys=["boundary","rate"]
    else:
        raise ValueError(label)
    shift=np.full(len(book),-1,dtype=np.int64)
    for _,p in book.groupby(keys):
        if len(p)==1:
            continue
        if label==SWAPS[0]:
            idx=p.sort_values("boundary").index.to_numpy()
            neighbor=(len(idx)//2)
        else:
            idx=rng.permutation(p.index)
            neighbor=1
        shift[idx]=np.roll(idx,neighbor)
    supported=np.flatnonzero(shift>=0)
    assert np.array_equal(np.sort(shift[supported]),supported)
    assert not (shift[supported]==supported).any()
    source=book.iloc[supported].reset_index(drop=True)
    donor=book.iloc[shift[supported]].reset_index(drop=True)
    change={"file":source.file.ne(donor.file),"rate":source.rate.ne(donor.rate),
            "boundary":source.boundary.ne(donor.boundary)}
    for k,values in change.items():
        assert values.eq(k not in keys).all(),(label,k)
    return shift


def packets(fields, scales):
    query,z=model_inputs(fields,scales)["hidden_aligned"]
    return query,z


def terminal(z):
    return z[:,:,-1:].expand_as(z)


def substitute(z, indices):
    if (indices<0).any():
        raise ValueError("Substitution requires registered donor windows")
    match=direction_matched(z[indices],z)
    peak=(match.norm(dim=1)-z.norm(dim=1)).abs().max().item()
    assert peak<3e-6,peak
    return match,peak
