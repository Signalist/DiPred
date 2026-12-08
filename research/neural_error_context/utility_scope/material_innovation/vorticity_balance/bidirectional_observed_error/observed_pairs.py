"""Strictly disjoint prefixes for matched two-sided backtests of observed targets."""

import torch

HORIZONS = (1, 2, 4)
TARGETS = (8, 9, 10, 11)
DIRECTIONS = ("forward", "backward")
SUPPORT = 5


def index_spec(direction, device):
    target = torch.tensor(TARGETS, device=device)
    lead = torch.tensor(HORIZONS, device=device)
    arm = -1 if direction == "forward" else 1
    indices = target[:, None, None]+arm*(lead[None, :, None]+torch.arange(SUPPORT-1, -1, -1, device=device))
    return indices, target, lead


def examples(x, rate, direction):
    slots, targets, leads = index_spec(direction, x.device)
    n, c, _, h, w = x.shape
    count = len(TARGETS)*len(HORIZONS)
    past = x[:, :, slots].permute(0, 2, 3, 1, 4, 5, 6).reshape(n*count, c, SUPPORT, h, w)
    cost = leads.repeat(n*len(TARGETS))
    time = rate.repeat_interleave(count)
    actual = x[:, :, targets].unsqueeze(3)
    return past, time, cost, actual


def forecast(model, x, rates, direction):
    past, time, lead, actual = examples(x, rates, direction)
    n, c, _, h, w = x.shape
    point, _ = model(past, time, lead)

    def restore(field):
        return field.reshape(n, len(TARGETS), len(HORIZONS), c, h, w).permute(0, 3, 1, 2, 4, 5)

    return restore(point), restore(past[:, :, -1]), actual


def split_errors(a, b, observed):
    # Evaluate the difference directly, so the shared target never enters the odd component.
    mean = observed-(a+b)/2
    difference = (b-a)/2
    return mean, difference


@torch.no_grad()
def audit(models, x, rates):
    reference = {k: forecast(models[k], x, rates, k)[0] for k in DIRECTIONS}
    for k, model in models.items():
        slots, targets, _ = index_spec(k, x.device)
        assert ((slots < targets[:, None, None]) if k == "forward" else
                (slots > targets[:, None, None])).all()
        assert slots.min() >= 0 and slots.max() < x.shape[2]
        for s in range(len(TARGETS)):
            for j in range(len(HORIZONS)):
                fixed = slots[s, j]
                perturb = torch.ones(x.shape[2], device=x.device, dtype=torch.bool)
                perturb[fixed] = False
                changed = x.clone()
                changed[:, :, perturb] += .375
                result = forecast(model, changed, rates, k)[0]
                assert torch.equal(reference[k][:, :, s, j], result[:, :, s, j])
    observed = x[:, :, TARGETS].unsqueeze(3)
    f, b = (reference[k] for k in DIRECTIONS)
    even, odd = split_errors(f, b, observed)
    moved, fixed = split_errors(f, b, observed+.375)
    assert torch.equal(fixed, odd)
    torch.testing.assert_close(moved-even, torch.full_like(even, .375), atol=2e-7, rtol=0)
    torch.testing.assert_close(even+odd, observed-f, atol=2e-7, rtol=0)
    torch.testing.assert_close(even-odd, observed-b, atol=2e-7, rtol=0)
