"""Train a corrector on a fixed 20-to-20 native prediction and residual target."""

import numpy as np
import torch

from ..structured_residual.core import correction
from ..structured_residual.train import batches, gradient_norm, inputs, orders
from .forecast import TRAINING, penalty


def trainable(model):
    return tuple(p for p in model.parameters() if p.requires_grad)


def optimizer(model):
    return torch.optim.AdamW(trainable(model), lr=TRAINING['optimizer_lr'], weight_decay=0.0001)


def losses(model, cache, ids, mean, scale, coordinates, kind, codec, rms, order, penalty_required):
    initial, history, base, target = inputs(cache, ids.to(mean.device))
    delta = correction(model, initial, history, base, mean, scale)
    error = (delta / scale - target).square().mean()
    if not penalty_required:
        return error, delta.new_zeros(()), delta.new_zeros(())
    reg, valid = penalty(delta, coordinates, kind, codec, rms, order)
    return error, reg, valid


def calibrate(model, cache, mean, scale, seed, coordinates, kind, codec, rms, shuffle, ratio):
    grads = []
    for ids, order in zip(batches(seed + 551, len(cache[1]), 8), orders(seed + 410, 8, shuffle, mean.device)):
        a, b, v = losses(model, cache, ids, mean, scale, coordinates, kind, codec, rms, order, True)
        parameters = trainable(model)
        g0 = gradient_norm(torch.autograd.grad(a, parameters, retain_graph=True))
        g1 = gradient_norm(torch.autograd.grad(b, parameters))
        grads.append([g0.item(), g1.item(), v.item()])
    average = np.mean(grads, 0)
    if not np.isfinite(average).all():
        raise ValueError('Nonfinite spectral calibration gradient')
    coefficient = float(ratio * average[0] / average[1]) if average[1] > 1e-12 else 0.
    return coefficient, {'gradients': grads, 'active': coefficient > 0}


def fit_stage(model, opt, cache, mean, scale, seed, steps, coordinates=None, kind=None, codec=None,
              rms=1., shuffle=False, coefficient=0.):
    model.train()
    measures = []
    acc = torch.zeros(4, device=mean.device)
    group = 0
    for i, (ids, order) in enumerate(zip(batches(seed, len(cache[1]), steps),
                                         orders(seed + 327, steps, shuffle, mean.device)), 1):
        opt.zero_grad(set_to_none=True)
        a, b, v = losses(model, cache, ids, mean, scale, coordinates, kind, codec, rms, order,
                         bool(coefficient))
        (a + coefficient * b).backward()
        g = torch.nn.utils.clip_grad_norm_(trainable(model), 1., error_if_nonfinite=True)
        opt.step()
        acc += torch.stack([a.detach(), b.detach(), v.detach(), g.detach()])
        group += 1
        if i % 100 == 0 or i == steps:
            measures.append(dict(zip(('data', 'structure', 'valid', 'gradient'), (acc/group).tolist())))
            acc.zero_()
            group = 0
    return measures

