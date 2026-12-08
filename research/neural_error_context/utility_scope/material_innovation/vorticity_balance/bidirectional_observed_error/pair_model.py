"""Use matched two-sided observed errors to predict a signed increment on a fixed issue."""

from dataclasses import dataclass
from math import sqrt

import torch
from torch import nn
from torch.nn import functional as F

from actual_transfer_model import ActualPredictorReadout
from episode_model import UNIT, coarse
from observed_pairs import DIRECTIONS, HORIZONS, TARGETS, forecast, split_errors
from residual_coordinates import previous_clock

ARMS = ("paired_error", "forward_error", "mispaired_odd", "motion_odd", "direct")


@dataclass
class PairInputs:
    item: object
    anchor: torch.Tensor
    keys: torch.Tensor
    even: torch.Tensor
    odd: torch.Tensor
    forward: torch.Tensor
    forward_action: torch.Tensor
    motion: torch.Tensor
    mispaired: torch.Tensor

    def __len__(self):
        return len(self.anchor)


def match_norm(vector, reference):
    length = vector.norm(dim=1, keepdim=True)
    target = reference.norm(dim=1, keepdim=True)
    alternate = torch.stack((-reference[:, 1], reference[:, 0]), dim=1)
    result = torch.where(length > 1e-10, vector*target/length.clamp_min(1e-10), alternate)
    return result


@torch.no_grad()
def prepare(item, anchor, observed, models):
    rates = item.base.fine.data.rates
    x = coarse(observed)
    anchors = {}
    for name in DIRECTIONS:
        output = [forecast(models[name], x[i], rates[i], name) for i in
                  torch.arange(len(x), device=x.device).split(24)]
        anchors[name] = tuple(torch.cat(tensors) for tensors in zip(*output))
    a, left, truth = anchors["forward"]
    b, right, _ = anchors["backward"]
    even, odd = split_errors(a, b, truth)
    source = truth.expand_as(even)
    motion = (right-left)/2
    curvature = source-(left+right)/2
    clock = .02*rates[:, None, None, None, None]
    offset = x.new_tensor(TARGETS)[None, :, None, None, None]-19
    past_t = (offset*clock/.22).expand(len(x), *even.shape[2:])
    lag = x.new_tensor(HORIZONS)[None, None, :, None, None]
    lead_t = (lag*clock/.10).expand_as(past_t)
    keys = torch.cat((((torch.cat((source, motion, curvature), dim=1))/UNIT).asinh(),
                      past_t[:, None], lead_t[:, None]), dim=1).flatten(2, 3)
    shifted = odd.roll((1, 5), dims=(2, 5))
    wrong = match_norm(shifted, odd)
    physical = match_norm(motion, odd)
    for result in (wrong, physical):
        torch.testing.assert_close(result.norm(dim=1), odd.norm(dim=1), rtol=2e-5, atol=2e-8)
    return PairInputs(item, anchor.clone(), keys, even.flatten(2, 3), odd.flatten(2, 3),
                      (truth-a).flatten(2, 3), (a-left).flatten(2, 3), physical.flatten(2, 3),
                      wrong.flatten(2, 3))


class PairCorrection(nn.Module):
    def __init__(self):
        super().__init__()
        core = ActualPredictorReadout()
        self.query, self.past, self.join = core.query, core.past, core.join
        self.key = nn.Conv3d(8, 12, (1, 3, 3), padding=(0, 1, 1))
        self.value = nn.Sequential(nn.Conv3d(12, 12, (1, 3, 3), padding=(0, 1, 1)), nn.SiLU())
        self.lookup = nn.Conv3d(22, 12, 1)
        self.decode = nn.Sequential(nn.Conv3d(34, 20, (1, 3, 3), padding=(0, 1, 1)),
                                    nn.SiLU(), nn.Conv3d(20, 2, 1))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def forward(self, pack, indices, mode):
        fine = pack.item.base.fine
        q, s, rates, v, _ = fine.reading(indices, 0, "pooled_free")
        q, s = self.query(q), self.past(s)
        past = s.unsqueeze(2).expand(-1, -1, q.shape[2], -1, -1)
        h = self.join(torch.cat((q, previous_clock(q, rates), past), dim=1))
        p = pack.anchor[indices]
        action = F.avg_pool3d(p-v, (1, 2, 2))
        h = torch.cat((h, (action/UNIT).asinh()), dim=1)
        query = self.lookup(F.avg_pool3d(h, (1, 2, 2)))
        known = pack.keys[indices]
        even = pack.even[indices]
        if mode == "direct":
            even, direction = torch.zeros_like(even), torch.zeros_like(even)
        elif mode == "forward_error":
            even, direction = pack.forward[indices], pack.forward_action[indices]
        else:
            source = {"paired_error": pack.odd, "mispaired_odd": pack.mispaired, "motion_odd": pack.motion}
            direction = source[mode][indices]
        pair = (torch.cat((even, direction), dim=1)/UNIT).asinh()
        weights = torch.einsum("ncthw,nckhw->ntkhw", query, self.key(known))/sqrt(query.shape[1])
        values = self.value(torch.cat((known, pair), dim=1))
        state = torch.einsum("ntkhw,nckhw->ncthw", weights.softmax(dim=2), values)
        high = F.interpolate(state, size=h.shape[2:], mode="trilinear", align_corners=False)
        raw = self.decode(torch.cat((h, high), dim=1))
        update = UNIT*F.interpolate(raw, size=p.shape[2:], mode="trilinear", align_corners=False)
        return p+update, update, state


@torch.inference_mode()
def predict(net, pack, mode):
    items = torch.arange(len(pack), device=pack.anchor.device)
    pairs = [net(pack, indices, mode)[:2] for indices in items.split(8)]
    return tuple(torch.cat(values) for values in zip(*pairs))
