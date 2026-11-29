"""One direct residual head with the archived feedback input layout."""

import torch

from research.corrector_residual_feedback.model import ARMS, base, encode, seeded

BRANCHES = {"CR0": "A", "CR-R": "B", "CR-RP": "E", "CR-E": "D", "CR-RE": "F"}


def historical_residual(observed, previous_native):
    return observed.double() - previous_native.double()


def design(observed, native, norm, scale, branch, history=None, reference=None):
    """Build inputs from released tensors and already observed frames."""
    current = base(observed, native, norm)
    mask = ARMS[BRANCHES[branch]]
    if branch == "CR0":
        zero = torch.zeros_like(observed)
        return encode(current, (zero, zero, zero), mask, scale)
    assert history is not None and history.shape == observed.shape
    if branch == "CR-R":
        return encode(current, (history, history, history), mask, scale)
    assert reference is not None and reference.shape == observed.shape
    remaining = history - reference.double()
    return encode(current, (history, reference, remaining), mask, scale)


def network(initial, device):
    return seeded(12, initial, device)


def correction(net, inputs, scale):
    return net(inputs) * scale
