"""Synthetic unit checks of the computation graph and endpoint convention."""

import torch

from research.dy_residual.model import ResidualIF, WINDOW
from research.dy_residual.train import training_loss


def small_fields():
    torch.manual_seed(60)
    torch.set_num_threads(1)
    return tuple(torch.randn(2, 2, WINDOW, 8, 8, dtype=torch.float64) for _ in range(3))


def test_boundary_and_batched_equivalence():
    history, base, target = small_fields()
    model = ResidualIF().double()
    i = model.interpolator
    context = i.encode(history, base)
    endpoint = target[:, :, -1]
    predicted = i.trajectory(context, endpoint)
    torch.testing.assert_close(predicted[:, :, -1], endpoint, atol=0, rtol=0)
    torch.testing.assert_close(i.at(context, endpoint, 0), torch.zeros_like(endpoint), atol=0, rtol=0)
    mixed = i.frame(context, endpoint, torch.tensor([0, WINDOW]))
    torch.testing.assert_close(mixed[0], torch.zeros_like(endpoint[0]), atol=0, rtol=0)
    torch.testing.assert_close(mixed[1], endpoint[1], atol=0, rtol=0)
    for lead in range(1, WINDOW):
        torch.testing.assert_close(predicted[:, :, lead - 1], i.at(context, endpoint, lead))


def test_frozen_interpolator_lookahead_transmits_input_gradients():
    history, base, target = small_fields()
    model = ResidualIF().double()
    model.interpolator.requires_grad_(False)
    first, second = model.lookahead(history, base, target[:, :, -1], torch.tensor([0, 18]))
    second_loss = (second - target[:, :, -1]).square().mean()
    gradient, = torch.autograd.grad(second_loss, first, retain_graph=True)
    assert gradient.abs().max().item() > 0
    second_loss.backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0 for p in model.forecaster.parameters())
    assert all(p.grad is None for p in model.interpolator.parameters())


def test_intermediate_loss_uses_first_forecaster_and_finite_difference():
    history, base, target = small_fields()
    model = ResidualIF().double()
    model.interpolator.requires_grad_(False)
    schedule = (0, 5, 10, 15)
    contexts = model.encode(history, base)
    trace = model.rollout(contexts, model.zero_state(base), schedule)
    path = model.interpolator.trajectory(contexts[0], trace.endpoints[-1])
    torch.testing.assert_close(model(history, base, schedule), path)
    torch.testing.assert_close(path[:, :, -1], trace.endpoints[-1], atol=0, rtol=0)
    loss = (path[:, :, 8] - target[:, :, 8]).square().mean()
    gradients = torch.autograd.grad(loss, trace.endpoints, retain_graph=True)
    assert all(torch.isfinite(g).all() and g.abs().max().item() > 0 for g in gradients)

    first_endpoint = trace.endpoints[0]
    parameter = model.forecaster.head[-1].bias
    first_param_vjp, = torch.autograd.grad(first_endpoint, parameter, grad_outputs=gradients[0])
    assert first_param_vjp.abs().max().item() > 0

    # Change the output of just the first F call. Later calls reuse its weights.
    direction = gradients[0] / gradients[0].norm()
    exact = (gradients[0] * direction).sum()
    estimates = []
    for shift in (1e-3, -1e-3):
        calls = []

        def perturb_first(_module, _args, output):
            calls.append(None)
            return output + shift * direction if len(calls) == 1 else output

        handle = model.forecaster.head[-1].register_forward_hook(perturb_first)
        with torch.no_grad():
            prediction = model(history, base, schedule)
            estimates.append((prediction[:, :, 8] - target[:, :, 8]).square().mean())
        handle.remove()
    difference = (estimates[0] - estimates[1]) / 2e-3
    torch.testing.assert_close(difference, exact, rtol=2e-4, atol=1e-10)


def test_joint_uses_both_networks_and_all_twenty_labels():
    history, base, target = small_fields()
    model = ResidualIF().double()
    schedule = (0, 5, 10, 15)
    prediction = model(history, base, schedule)
    loss = training_loss(model, 'path', history, base, target, None, schedule)
    torch.testing.assert_close(loss, (prediction - target).square().mean())
    label_gradient, = torch.autograd.grad(
        training_loss(model, 'path', history, base, target.requires_grad_(), None, schedule), target)
    assert (label_gradient.square().sum((0, 1, 3, 4)) > 0).all()
    loss.backward()
    for network in (model.interpolator, model.forecaster):
        assert any(p.grad is not None and p.grad.abs().max() > 0 for p in network.parameters())
