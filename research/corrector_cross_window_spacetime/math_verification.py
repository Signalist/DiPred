"""Executable verification of time stencils and preservation of legacy losses."""

import torch

from research.corrector_residual_optimization.model import components

from .loss import BOUNDARY, TERMS, boundary_differences, loss_values, weights_for
from .matrix import factorial_name, grid, pressure_grid


def verify_math():
    direct = torch.arange(20, dtype=torch.float64).reshape(1, 1, 20, 1, 1)
    prediction = (direct.square() + 11).requires_grad_()
    history = torch.cat((direct[:, :, :-2], torch.tensor([4., 7.]).reshape(1, 1, 2, 1, 1)),
                        dim=2).requires_grad_()
    jump, first, second = boundary_differences(prediction, history)
    assert [v.item() for v in (jump, first, second)] == [4., 1., -3.]
    sequence = torch.cat((history.detach()[:, :, -2:], prediction), dim=2)
    vel = sequence.diff(dim=2)[:, :, 1:]
    acc = sequence.diff(n=2, dim=2)
    assert vel.shape[2] == acc.shape[2] == 20
    assert torch.equal(vel[:, :, 0], jump)
    assert torch.equal(acc[:, :, 0], first) and torch.equal(acc[:, :, 1], second)
    grad_prediction, grad_history = torch.autograd.grad(
        sum(v.square().mean() for v in (jump, first, second)), (prediction, history), allow_unused=True)
    assert grad_history is None
    assert torch.count_nonzero(grad_prediction[:, :, :2]) == 2
    assert not torch.count_nonzero(grad_prediction[:, :, 2:])

    rng = torch.Generator().manual_seed(42)
    pred, truth, observed = [torch.randn(2, 2, 20, 4, 5, generator=rng, dtype=torch.float64) for _ in range(3)]
    common = dict(zip(TERMS, (.1, .01, .2, .3)))
    specs = grid()
    add = weights_for(specs["CR-R-J4-cross-add"], common)
    full = weights_for(specs["CR-R-J4-cross-mean"], common)
    ordinary = loss_values(pred, truth, observed, {})
    assert torch.equal(ordinary["mse"], (pred-truth).square().mean())
    actual = loss_values(pred, truth, observed, add)
    baseline = components(pred, truth, TERMS)
    assert all(torch.equal(actual[t], baseline[t]) and add[t] == common[t] for t in TERMS)
    assert add[BOUNDARY[0]] == common["velocity"] / 19
    assert add[BOUNDARY[1]] == common["acceleration"] / 18
    assert len(pressure_grid()) == 9
    for omitted, term in enumerate(TERMS):
        bits = [int(i != omitted) for i in range(4)]
        weights = weights_for(specs[factorial_name("CR-R", bits)], common)
        assert weights == {k: v for k, v in common.items() if k != term}
    different_truth = loss_values(pred, torch.zeros_like(truth), observed, add)
    assert all(torch.equal(actual[t], different_truth[t]) for t in (*BOUNDARY, *TERMS[2:]))
    assert torch.equal(actual["magnitude"], different_truth["magnitude"])
    assert not torch.equal(actual["direction"], different_truth["direction"])
    assert different_truth["direction"].item() == 0.

    whole = torch.cat((observed[:, :, -2:], pred), dim=2)
    first_cross = full["velocity"] * actual["velocity"] + full[BOUNDARY[0]] * actual[BOUNDARY[0]]
    second_cross = full["acceleration"] * actual["acceleration"] + full[BOUNDARY[1]] * actual[BOUNDARY[1]]
    vel_error = abs(float(first_cross - common["velocity"] * whole.diff(dim=2)[:, :, 1:].square().mean()))
    acc_error = abs(float(second_cross - common["acceleration"] * whole.diff(n=2, dim=2).square().mean()))
    assert max(vel_error, acc_error) < 1e-14
    return dict(passed=True, internal_vel_terms=19, internal_acc_terms=18, cross_vel_terms=20,
                cross_acc_terms=20, test_boundary=[4., 1., -3.], no_history_gradient=True,
                original_terms_preserved=True, future_target_excluded_from_smoothing=True,
                cross_mean_velocity_error=vel_error, cross_mean_acceleration_error=acc_error,
                main_cells=len(specs), pressure_cells=2*len(pressure_grid()))
