"""Validation-only interventions in the residual state and autograd checks."""

import torch

from .data import CFG, normalized
from .model import WINDOW
from .train import field_mse


def gradient_path(model, history, base, target, frozen):
    """Measure the middle-frame gradient along the complete real rollout."""
    model.interpolator.requires_grad_(not frozen)
    schedule = CFG['schedules']['sparse']
    contexts = model.encode(history, base)
    trace = model.rollout(contexts, model.zero_state(base), schedule)
    estimate = model.interpolator.trajectory(contexts[0], trace.endpoints[-1])
    lead = 9
    loss = (estimate[:, :, lead - 1] - target[:, :, lead - 1]).square().mean()
    param = model.forecaster.head[-1].bias
    gradients = torch.autograd.grad(loss, (*trace.endpoints, param), retain_graph=True)
    # VJP through the first invocation only. The total parameter gradient includes all calls.
    first_param, = torch.autograd.grad(trace.endpoints[0], param, grad_outputs=gradients[0],
                                       retain_graph=not frozen)
    result = {
        'middle_lead': lead, 'loss_normalized': loss.item(), 'frozen_interpolator': frozen,
        'f_call_leads': schedule, 'endpoint_gradient_l2': [g.norm().item() for g in gradients[:-1]],
        'first_f_bias_vjp_l2': first_param.norm().item(),
        'shared_f_bias_gradient_l2': gradients[-1].norm().item(),
    }
    if not frozen:
        i_param, = torch.autograd.grad(loss, model.interpolator.head[-1].bias)
        result['i_bias_gradient_l2'] = i_param.norm().item()
    if min(*result['endpoint_gradient_l2'], result['first_f_bias_vjp_l2']) <= 0:
        raise RuntimeError('Middle-frame supervision has no path through one of the F calls')
    return result


def rmse(a, b, scale):
    return ((a - b) * scale).double().square().mean().sqrt().item()


@torch.no_grad()
def interpolator_only(model, values, mean, scale):
    h, b, truth = values
    history, base, target = normalized(values, mean, scale)
    context = model.interpolator.encode(history, base)
    predicted = model.interpolator.trajectory(context, target[:, :, -1])
    return field_mse(b, predicted * scale, truth).double().mean((0, 2)).tolist()


@torch.no_grad()
def interdependence(model, values, cases, mean, scale, schedule):
    _, physical_base, truth = values
    history, base, target = normalized(values, mean, scale)
    horizon_target = target[:, :, -1]
    spatial_scale = scale[:, :, 0]
    fraction = CFG['diagnostic_swap_fraction']
    donors = []
    for index, case in enumerate(cases):
        # Circularly select a donor from another trajectory, preserving the origin index.
        donors.append(next((index + k) % len(cases) for k in range(1, len(cases))
                           if cases[(index + k) % len(cases)]['file'] != case['file']
                           and cases[(index + k) % len(cases)]['start'] == case['start']))
    i, f = model.interpolator, model.forecaster
    i_context, f_context = model.encode(history, base)
    trace = model.rollout((i_context, f_context), model.zero_state(base), schedule)
    rounds = []
    previous = None
    for lead, state, endpoint in zip(schedule, trace.states, trace.endpoints):
        clock = base.new_full((len(base),), lead)
        swapped = state.lerp(state[donors], fraction)
        from_swap = f.frame(f_context, swapped, clock)
        from_zero = f.frame(f_context, torch.zeros_like(state), clock)
        oracle_state = i.at(i_context, horizon_target, lead)
        from_oracle_state = f.frame(f_context, oracle_state, clock)
        rounds.append({
            'call_lead': lead,
            'deployed_endpoint_mse': rmse(endpoint, horizon_target, spatial_scale) ** 2,
            'oracle_state_endpoint_mse': rmse(from_oracle_state, horizon_target, spatial_scale) ** 2,
            'state_vs_oracle_rmse': rmse(state, oracle_state, spatial_scale),
            'state_swap_rmse': rmse(swapped, state, spatial_scale),
            'endpoint_response_to_state_swap_rmse': rmse(from_swap, endpoint, spatial_scale),
            'endpoint_response_to_zero_state_rmse': rmse(from_zero, endpoint, spatial_scale),
            'endpoint_change_from_previous_rmse': None if previous is None else rmse(endpoint, previous, spatial_scale),
        })
        previous = endpoint

    endpoint = trace.endpoints[-1]
    swapped = endpoint.lerp(endpoint[donors], fraction)
    estimates = {
        'true_endpoint_oracle': i.trajectory(i_context, horizon_target),
        'predicted_endpoint': i.trajectory(i_context, endpoint),
        'swapped_predicted_endpoint': i.trajectory(i_context, swapped),
        'zero_endpoint': i.trajectory(i_context, torch.zeros_like(endpoint)),
    }
    interior = slice(None, WINDOW - 1)
    perturbation = {
        'endpoint_swap_rmse': rmse(swapped, endpoint, spatial_scale),
        'interior_response_to_endpoint_swap_rmse': rmse(
            estimates['swapped_predicted_endpoint'][:, :, interior],
            estimates['predicted_endpoint'][:, :, interior], scale),
        'interior_response_to_zero_endpoint_rmse': rmse(
            estimates['zero_endpoint'][:, :, interior], estimates['predicted_endpoint'][:, :, interior], scale),
        'swap_fraction': fraction,
    }
    curves = {key: field_mse(physical_base, result * scale, truth).double().mean((0, 2)).tolist()
              for key, result in estimates.items()}
    return {'rounds': rounds, 'endpoint_perturbation': perturbation, 'curves': curves}
