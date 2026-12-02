import pytest
import torch

from .core import Corrector, Native, rollout
from .data import policy_cache
from .evaluate import window_metrics
from .spectrum import describe, patch_matrix, regularizer, similarities
from .train import objective, orders


def test_patch_coordinates_and_svd():
    frame = torch.arange(2*8*8).reshape(2, 8, 8).double()
    patched = patch_matrix(torch.stack((frame, frame + 1000)))
    expected = torch.stack([frame[:, y:y+4, x:x+4].reshape(-1)
                            for y in (0, 4) for x in (0, 4)], dim=1)
    assert patched.shape == (2, 32, 4)
    assert torch.equal(patched, torch.stack((expected, expected + 1000)))
    field = torch.randn(10, 2, 32, 64, generator=torch.Generator().manual_seed(495)).double()
    axes, stats = describe(field)
    left, singular, _ = torch.linalg.svd(patch_matrix(field), full_matrices=False)
    assert torch.allclose(axes @ axes.mT, left[..., :4] @ left[..., :4].mT)
    assert torch.allclose(stats['energy'], singular[..., :4].square().sum(-1) / singular.square().sum(-1))


def test_mode_assignment_handles_permutation_and_keeps_mode_distinct():
    first = torch.eye(4)
    flipped = first[:, [1, 0, 3, 2]] * torch.tensor([-1, 1, -1, 1])
    assert similarities(first, flipped, True) == 1
    rotated = (first + flipped) / 2**0.5
    assert torch.allclose(similarities(first, rotated, False), torch.ones(()))
    assert torch.allclose(similarities(first, rotated, True), torch.tensor(0.5))


@pytest.mark.parametrize('kind', ['sub', 'mode'])
def test_regularizer_gradient_finite_nonzero_and_matches_finite_difference(kind):
    torch.manual_seed(8213)
    field = torch.randn(1, 2, 5, 32, 64, dtype=torch.float64)
    weights = torch.nn.Parameter(torch.ones(2, 5, 1, 1, dtype=field.dtype))
    direction = torch.randn_like(weights)
    order = torch.arange(field.size(2))

    def loss(parameter):
        return regularizer(field * parameter, kind, order)

    value, valid = loss(weights)
    grad, = torch.autograd.grad(value, weights)
    assert valid > 0
    assert torch.isfinite(grad).all() and grad.norm() > 0
    eps = 1e-5
    approximate = (loss(weights + eps * direction)[0] - loss(weights - eps * direction)[0]) / (2*eps)
    assert torch.allclose((grad * direction).sum(), approximate, atol=1e-7, rtol=1e-4)
    zero = torch.zeros_like(field).requires_grad_()
    value, valid = regularizer(zero, kind, order)
    assert value == 0 and valid == 0
    assert torch.count_nonzero(torch.autograd.grad(value, zero)[0]) == 0


@pytest.mark.parametrize('family', ['C', 'R'])
def test_lambda_zero_preserves_loss_gradients(monkeypatch, family):
    import research.structured_residual.train as train

    torch.manual_seed(2912)
    model = Corrector(family)
    base, start, now, target = torch.randn(4, 1, 2, 20, 8, 8)
    delta = model(start, now, base)
    params = tuple(model.parameters())
    baseline = objective(delta, target, 1., None, 0., None)[0]
    baseline_grad = torch.autograd.grad(baseline, params, retain_graph=True)

    def forbid(*args):
        raise AssertionError('Lambda=0 called a regularizer')

    monkeypatch.setattr(train, 'regularizer', forbid)
    for kind in ('time', 'sub', 'mode'):
        fitted = objective(delta, target, 1., kind, 0., torch.arange(20))[0]
        grad = torch.autograd.grad(fitted, params, retain_graph=True)
        assert torch.equal(fitted, baseline)
        assert all(torch.equal(a, b) for a, b in zip(grad, baseline_grad))


def test_shuffle_preserves_degrees_and_rejects_all_temporal_adjacency():
    for path in orders(9312, 100, True, 'cpu'):
        assert path[0] == 0 and path[-1] == 19
        assert torch.equal(path.sort().values, torch.arange(20))
        assert path.diff().abs().min() >= 2


def test_backbone_frozen_and_exactly_four_denoising_calls():
    native = Native(device='cpu')
    original = {key: val.detach().clone() for key, val in native.state_dict().items()}
    denoising = []
    native.predictor.net.register_forward_hook(lambda *_: denoising.append(1))
    initial = torch.zeros(1, 2, 20, 32, 64).requires_grad_()
    c0 = Corrector('C')
    optimizer = torch.optim.AdamW(c0.parameters())
    blocks = list(rollout(native, c0, initial, 2, native.mean, native.std))
    blocks[-1][-1].square().mean().backward()
    optimizer.step()
    assert all(not p.requires_grad and p.grad is None for p in native.parameters())
    assert not native.training and not native.predictor.training
    assert all(torch.equal(val, native.state_dict()[key]) for key, val in original.items())
    assert len(denoising) == 8 and native.calls == 2


def test_cache_labels_and_inference_feedback_ignore_unobserved_truth():
    class Base:
        def __call__(self, history):
            return 2*history + 1

    def fixed_model(initial, history, base):
        return torch.ones_like(base) * 3

    initial = torch.randn(1, 2, 20, 6, 6)
    target_a = torch.randn(1, 2, 40, 6, 6)
    target_b = torch.randn_like(target_a)
    frames_a = torch.cat((initial, target_a), dim=2)
    frames_b = torch.cat((initial, target_b), dim=2)
    opts = {'depth': 2, 'mean': 0, 'scale': 2}
    cache_a = policy_cache(Base(), fixed_model, [({}, frames_a[0])], **opts)
    cache_b = policy_cache(Base(), fixed_model, [({}, frames_b[0])], **opts)
    for a, b in zip(cache_a[:3], cache_b[:3]):
        assert torch.equal(a, b)
    assert not torch.equal(cache_a[3], cache_b[3])
    prediction = list(rollout(Base(), fixed_model, initial, 2, 0, 2))
    assert torch.equal(prediction[1][0], prediction[0][-1])
    for w, (history, main, _, _) in enumerate(prediction):
        assert torch.equal(cache_a[1][w], history[0])
        assert torch.equal(cache_a[2][w], main[0])
        assert torch.equal(cache_a[3][w], (target_a[0, :, 20*w:20*(w+1)] - main[0])/2)


def test_recurrent_initialization_and_step_inputs():
    torch.manual_seed(83211)
    r = Corrector('R')
    n = Corrector('N')
    n.load_state_dict(r.state_dict())
    origin, history, base = torch.randn(3, 1, 2, 20, 6, 6)
    previous_r, previous_n = [], []
    r.step_state.register_forward_pre_hook(lambda _, inputs: previous_r.append(inputs[0].detach()))
    n.step_state.register_forward_pre_hook(lambda _, inputs: previous_n.append(inputs[0].detach()))
    rec, ctl = r(origin, history, base), n(origin, history, base)
    assert torch.equal(rec[:, :, 0], ctl[:, :, 0])
    assert len(previous_r) == len(previous_n) == 19
    assert torch.equal(torch.stack(previous_r, dim=2), rec[:, :, :-1])
    assert torch.equal(torch.stack(previous_n, dim=2), base.diff(dim=2))
    after = r(origin, history * 3, base - 1)
    assert not torch.equal(rec[:, :, 0], after[:, :, 0])
    assert torch.equal(after, r(origin, history * 3, base - 1))


def test_window_mean_fluctuation_and_boundary_partition():
    torch.manual_seed(932)
    pred, true, delta = torch.randn(3, 2, 2, 20, 8, 8)
    last_error = torch.ones_like(true[:, :, 0])
    scores = window_metrics(pred, true, delta, last_error, 1)
    assert torch.allclose(scores['mse'].mean(dim=1), scores['mean_error'] + scores['fluctuation_error'])
    assert torch.allclose(scores['boundary_increment_error'], (pred[:, :, 0] - true[:, :, 0] - last_error).square().mean((-1, -2)))
