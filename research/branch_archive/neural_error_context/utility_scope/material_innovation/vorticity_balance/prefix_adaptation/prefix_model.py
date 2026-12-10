"""Observed-prefix calibration and a physical residual on a frozen forecast."""

import torch
from torch import nn

from build_issue import CUTS
from hindcast_model import ResidualHead
from sequence_model import UNIT, low
from train_span import SpanHead

ARMS = ("no_step", "one_step", "ridge", "mispaired")
BASIS = 8


def prefix_inputs(past, rates, leads):
    """past is an actually available velocity prefix, on the low-band grid."""
    recent = past[:, :, -4:]
    last = recent[:, :, -1]
    fields = (last, last - recent[:, :, -2], last - recent[:, :, 0],
              last - recent.mean(2), last - past.mean(2))
    spatial = (torch.cat(fields, dim=1) / UNIT).asinh()
    scale = rates / 2
    clock = torch.stack((scale, leads * scale / 4), dim=1)
    clock = clock[:, :, None, None].expand(-1, -1, *last.shape[-2:])
    return torch.cat((spatial, clock), dim=1), last


class PrefixVelocity(nn.Module):
    """Shared spatial directions fitted to observed velocity innovations."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Conv2d(12, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(16, 2 * BASIS, 1))
        self.readout = nn.Parameter(torch.zeros(2, BASIS))

    def forward(self, past, rates, leads):
        field, last = prefix_inputs(past, rates, leads)
        basis = self.encoder(field).tanh().reshape(len(past), 2, BASIS, *last.shape[-2:])
        offset = (basis * self.readout[None, :, :, None, None]).sum(2)
        return last + UNIT * offset, basis

    def issue(self, x, rates, cuts=CUTS):
        means, designs = [], []
        for cut in cuts:
            prefix = x[:, :, :cut].repeat_interleave(4, dim=0)
            lead = torch.arange(1, 5, device=x.device).repeat(len(x))
            point, design = self(prefix, rates.repeat_interleave(4), lead)
            means.append(point.unflatten(0, (len(x), 4)))
            designs.append(design.unflatten(0, (len(x), 4)))
        return torch.cat(means, 1), torch.cat(designs, 1)


def target_suffix(x, cuts=CUTS):
    return torch.cat([x[:, :, c:c+4].transpose(1, 2) for c in cuts], 1)


def updates(basis, errors, arms=ARMS):
    """One analytic MSE gradient step from the frozen last-layer weights.

    Gram and RHS average the identical support pixels and times in each arm.
    Mispaired residual rolls the four leads within each issue, retaining norms.
    """
    n, t, _, _, h, w = basis.shape
    design = basis.permute(0, 2, 1, 4, 5, 3).reshape(n, 2, t * h * w, BASIS).float()
    labels = errors.transpose(1, 2).reshape(n, 2, t * h * w, 1)
    factor = 1 / design.shape[-2]
    transpose = design.transpose(-2, -1)
    result = {}
    if "no_step" in arms:
        result["no_step"] = design.new_zeros(n, 2, BASIS)
    if len(result) == len(arms):
        return result
    gram = (transpose @ design) * factor
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(-1, keepdim=True)
    eta = trace.clamp_min(0.01).reciprocal()[..., None]
    if "one_step" in arms or "ridge" in arms:
        rhs = (transpose @ labels) * factor
        if "one_step" in arms:
            result["one_step"] = (eta * rhs).squeeze(-1)
        if "ridge" in arms:
            identity = torch.eye(BASIS, device=gram.device, dtype=gram.dtype)
            damping = 0.1 * trace + 0.01
            result["ridge"] = torch.linalg.solve(gram + damping[..., None] * identity, rhs).squeeze(-1)
    if "mispaired" in arms:
        wrong = errors.unflatten(1, (-1, 4)).roll(2, dims=2).flatten(1, 2)
        wrong = wrong.transpose(1, 2).reshape_as(labels)
        result["mispaired"] = (eta * ((transpose @ wrong) * factor)).squeeze(-1)
    return result


def apply_update(basis, weight):
    return (basis * weight[:, None, :, :, None, None]).sum(3)


def query_parts(model, x, base, rates, lag):
    # Every query prefix ends strictly before its target on the issued path.
    # The only post-origin values here come from the frozen legal forecast.
    path = torch.cat((x, base), 2)
    count = 20
    end = torch.arange(20 + 1 - lag, 20 + 1 - lag + count, device=x.device)
    take = end[:, None] + torch.arange(-16, 0, device=x.device)
    past = path[:, :, take].transpose(1, 2).flatten(0, 1)
    lead = torch.full_like(rates.repeat_interleave(count), lag)
    point, basis = model(past, rates.repeat_interleave(count), lead)
    return (point.unflatten(0, (len(x), count)),
            basis.unflatten(0, (len(x), count)))


def context(model, x, base, rates, arms=ARMS):
    x, base = low(x), low(base)
    point, design = model.issue(x, rates)
    error = (target_suffix(x) - point) / UNIT
    weights = updates(design, error, arms)
    suffix = (point - target_suffix(x)) / UNIT
    # All heads, including no-step, see the same signed errors and raw inputs.
    query = [query_parts(model, x, base, rates, lag) for lag in (1, 4)]
    ref = base.transpose(1, 2)
    fitted = [(p - ref) / UNIT for p, _ in query]
    output = {}
    for arm in arms:
        response = [apply_update(phi, weights[arm]) for _, phi in query]
        output[arm] = torch.cat(fitted + response, dim=2).asinh().transpose(1, 2).contiguous()
    return output, suffix.asinh()


class AdaptHead(SpanHead):
    def __init__(self, width=12):
        ResidualHead.__init__(self, width)
        self.query[0] = nn.Conv2d(26, width, 3, padding=1)
        self.encoder[0] = nn.Conv2d(18, width, 3, padding=1)

    def forward(self, current, tokens, frozen, direction):
        return super().forward(current, tokens, frozen, direction, "observed")
