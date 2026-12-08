"""Construct the issued rank-matched resolved momentum directions."""

import pandas as pd
import torch
from torch.nn import functional as F

from episode_model import coarse
from flux_context import moment
from probe_flux_direction import block, centered, divergence, norm, orthogonal, unit

SINGLES = ("history_momentum", "expert_momentum", "linear_momentum", "blend_momentum")
EXTRAS = ("blend_interaction", "reversed_interaction", "persistence_interaction")
PAIR = "both_endpoint_momenta"


def blend_weight(meta, table, like):
    keys = pd.MultiIndex.from_frame(meta[["medium", "fold", "rate"]])
    return torch.as_tensor(table.loc[keys].to_numpy(), dtype=torch.float64, device=like.device)[:, None, None, None, None]


def momentum_directions(meta, table, x, native, history, expert, anchor):
    b, h, e, actual = [coarse(field.double()) for field in (native, history, expert, anchor)]
    a = blend_weight(meta, table, actual)
    exact = (1-a)*h + a*e
    torch.testing.assert_close(actual, exact, atol=3e-7, rtol=2e-6)
    dx, dy = [torch.as_tensor(meta[k].to_numpy(), dtype=torch.float64, device=b.device)[:, None, None, None]*4
              for k in ("dx_m", "dy_m")]
    dt = torch.as_tensor(meta.actual_dt_s.to_numpy(), dtype=torch.float64, device=b.device)[:, None, None, None, None]

    def force(q):
        return divergence(moment(q), dx, dy) * dt

    j_h, j_e, j_mix = (force(q) for q in (h, e, exact))
    linear = (1-a)*j_h + a*j_e
    cross = -a*(1-a)*force(e-h)
    torch.testing.assert_close(j_mix, linear+cross, atol=8e-14, rtol=5e-10)
    j_actual = force(actual)
    torch.testing.assert_close(j_actual, j_mix, atol=1e-7, rtol=8e-6)
    persist = coarse(x[:, :, -1:].double())
    same_weight_history = -a*(1-a)*force(h-persist)

    original_span = []
    for issued in (b, h):
        difference = F.pad(centered(issued-actual)[..., 1:-1, 1:-1], (1, 1, 1, 1))
        original_span.append(unit(orthogonal(block(difference), original_span), 1e-9))

    def available(q, bases):
        return orthogonal(block(centered(q)), bases)

    singles = {name: unit(available(q, original_span), 1e-10)
               for name, q in zip(SINGLES, (j_h, j_e, linear, j_actual))}
    endpoint = []
    for field in (j_h, j_e):
        endpoint.append(unit(available(field, [*original_span, *endpoint]), 1e-10))
    remainder = [available(q, [*original_span, *endpoint])
                 for q in (cross, cross.flip(2), same_weight_history)]
    shared = torch.stack([norm(q) > 1e-10 for q in remainder]).all(0) & (a > 0) & (a < 1)
    extras = {name: torch.where(shared, unit(q, 1e-10), 0.) for name, q in zip(EXTRAS, remainder)}
    for v in extras.values():
        assert torch.equal(norm(v) > .5, shared)
        for control in (*original_span, *endpoint):
            assert (v*control).sum(-1).abs().max() < 1e-6
    energy_axes = (1, 2, 3, 4)
    weight_info = dict(expert_weight=a.flatten().cpu().numpy(),
                       split_identity_max=(j_mix-linear-cross).abs().flatten(1).amax(1).cpu().numpy(),
                       mixture_active=(shared.flatten(1).any(1)).cpu().numpy(),
                       comparable_tiles=shared.flatten(1).sum(1).cpu().numpy(),
                       interaction_energy=cross.square().mean(energy_axes).cpu().numpy(),
                       endpoint_momentum_energy=linear.square().mean(energy_axes).cpu().numpy())
    return singles, tuple(endpoint), extras, weight_info
