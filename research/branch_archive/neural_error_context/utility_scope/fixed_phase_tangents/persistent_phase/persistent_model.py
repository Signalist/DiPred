"""Matched lead-wise access to the encoded phase error state."""

import torch
from torch import nn
from torch.nn import functional as F

from phase_basis import limit

ARMS = {
    "signed_persistent": ("signed_state", True),
    "signed_initial": ("signed_state", False),
    "shifted_persistent": ("shifted_state", True),
    "empty_persistent": ("empty_state", True),
}
LINEAR = {
    "signed_linear": "signed_state",
    "shifted_linear": "shifted_state",
    "empty_linear": "empty_state",
}


class PersistentPhaseState(nn.Module):
    def __init__(self, nquery):
        super().__init__()
        hidden = 20
        self.support = nn.GRU(16, hidden, batch_first=True)
        self.input = nn.Linear(nquery, hidden)
        self.state = nn.GRU(hidden, hidden, batch_first=True)
        self.output = nn.Linear(3*hidden, 8)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, observed, null_observed, query, jac, budget, direct):
        _, initial = self.support(observed)
        _, null = self.support(null_observed)
        current = F.silu(self.input(query))
        state, _ = self.state(current, initial)
        confidence = (initial if direct else null).transpose(0, 1).expand_as(state)
        displacement = 3*self.output(torch.cat((state, current, confidence), dim=-1)).tanh()
        coefficients = (jac@displacement.unsqueeze(-1)).squeeze(-1)
        return limit(coefficients, budget), state.var(unbiased=False)


def feed(packet, arm, ids, evidence=None):
    support, direct = ARMS[arm]
    if evidence is not None:
        support = evidence
    return (packet["observed"][support][ids], packet["observed"]["empty_state"][ids],
            packet["instant"][ids], packet["jac"][ids], packet["cap"][ids], direct)


def basis_features(packet, variant):
    """Source-standardized ridge features with lead interactions for persistent evidence."""
    lead = packet["instant"][:, :, :1]
    cadence = packet["instant"][:, :, 1:2]
    obs = packet["observed"][variant]
    provenance = obs[:, :, 8:].flatten(1)[:, None].expand(-1, lead.shape[1], -1)
    evidence = obs[:, :, :8].flatten(1)[:, None].expand_as(provenance)
    return torch.cat((lead, lead.square(), cadence, provenance, evidence, lead*evidence), dim=-1)
