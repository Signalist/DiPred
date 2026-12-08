"""Matched normalized-risk heads on the same orthogonal velocity space."""

from dataclasses import dataclass, fields, replace
from types import SimpleNamespace

import torch

from intersection import field, orthogonal, patches, unit
from pair_model import PairCorrection, PairInputs, prepare as prepare_pair

ARMS = ("paired_error", "direct")
DENSITIES = ("sparse", "dense")


@dataclass
class Query:
    fields: tuple

    def reading(self, item, center, arm):
        if center != 0 or arm != "pooled_free":
            raise ValueError("Only the frozen reference query is defined.")
        return tuple(p[item] for p in self.fields)


@dataclass
class CoverageInputs:
    pair: PairInputs
    axes: torch.Tensor

    @property
    def anchor(self):
        return self.pair.anchor

    def __len__(self):
        return len(self.pair)


def with_query(values):
    return SimpleNamespace(base=SimpleNamespace(fine=Query(values)))


@torch.no_grad()
def prepare(item, point, past, auxiliary):
    original = prepare_pair(item, point, past, auxiliary)
    fine = item.base.fine
    example = fine.reading(torch.arange(len(past), device=past.device), 0, "pooled_free")
    a = patches(fine.data.direction).double()
    b = patches(fine.data.native-fine.data.centers[:, 1]).double()
    u = unit(a)
    v = unit(b-(u*b).sum(-1, keepdim=True)*u)
    return CoverageInputs(replace(original, item=with_query(example)), torch.stack((u, v), dim=3))


def combine(first, second):
    f, s = first.pair, second.pair
    inputs = {k.name: torch.cat((getattr(f, k.name), getattr(s, k.name))) for k in fields(PairInputs)
              if k.name != "item"}
    query = tuple(torch.cat((a,b)) for a,b in zip(f.item.base.fine.fields, s.item.base.fine.fields))
    return CoverageInputs(PairInputs(item=with_query(query), **inputs),
                          torch.cat((first.axes, second.axes)))


class CoverageModel(PairCorrection):
    def forward(self, pack, ids, arm):
        _, velocity, state = super().forward(pack.pair, ids, arm)
        valid = orthogonal(patches(velocity).double(), pack.axes[ids])
        delta = field(valid, velocity)
        return pack.anchor[ids]+delta, delta, state


@torch.inference_mode()
def predict(model, values, arm):
    ids = torch.arange(len(values), device=values.anchor.device)
    results = [model(values, subset, arm)[:2] for subset in ids.split(8)]
    return tuple(torch.cat(group) for group in zip(*results))
