"""Index complete source and held Windows on the common physical clock."""
import torch

from episode_model import coarse


def paired_indices(rows):
    pairs = rows.assign(position=range(len(rows))).pivot(index=["file", "boundary"],
                                                         columns="rate", values="position")
    assert list(pairs.columns) == [1, 2] and not pairs.isna().any().any()
    return pairs[1].to_list(), pairs[2].to_list()


def common_values(x, rows, *, exact=False):
    fast, slow = paired_indices(rows)
    a, b = x[fast, :, 1::2], x[slow, :, :10]
    if exact:
        assert torch.equal(a, b), "Paired physical targets differ"
    return a, b


def common_motion(x):
    return x - x.mean(dim=2, keepdim=True)


def time_sites(x, *, dynamic=True):
    v = coarse(x)
    if dynamic:
        v = common_motion(v)
    return v.flatten(1, 2).flatten(2).transpose(1, 2).double()
