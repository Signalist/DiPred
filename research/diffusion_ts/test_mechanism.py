import torch

from .model import JointDenoiser, coefficients, interleaved_mask, noise_state, observed_error, sample


def fields():
    draw = torch.Generator().manual_seed(42)
    return [torch.randn((2, 2, 20, 4, 8), generator=draw, dtype=torch.float64) for _ in range(5)]


def test_field_residual_translation_and_parseval():
    truth, base, pred_residual, noise, _ = fields()
    a, sigma = coefficients(torch.tensor([0.3, 0.8], dtype=truth.dtype))
    torch.testing.assert_close((truth - base - pred_residual).square(),
                               (truth - (base + pred_residual)).square())
    residual = truth - base
    torch.testing.assert_close(noise_state(truth, noise, a, sigma) - a * base,
                               noise_state(residual, noise, a, sigma))
    assert not torch.allclose(noise_state(truth, noise, a, sigma) - base,
                              noise_state(residual, noise, a, sigma))
    fft = torch.fft.fft(residual, dim=2, norm='forward')
    torch.testing.assert_close(fft.abs().square().mean() * 20, residual.square().mean())


def test_masked_unmasked_history_gradients_and_paired_ddim():
    torch.manual_seed(42)
    model = JointDenoiser().double().eval().requires_grad_(False)
    observed, base, noise_h, noise_r, _ = fields()
    for hidden in (None, interleaved_mask(torch.tensor([0, 3]))):
        first = sample(model, observed, base, noise_h, noise_r, 4)
        replay = sample(model, observed, base, noise_h, noise_r, 4)
        torch.testing.assert_close(first, replay, rtol=0, atol=0)

        def inspect(index, step, observed_s, state, time, history, residual, gradient):
            assert not torch.equal(history, observed)
            assert gradient.norm() > 0
            if index == 1:
                direction = -gradient / gradient.norm()
                epsilon = 1e-4
                with torch.no_grad():
                    plus, _ = model(observed_s, state + epsilon * direction, base, time)
                    minus, _ = model(observed_s, state - epsilon * direction, base, time)
                    change = (observed_error(plus, observed, hidden).sum()
                              - observed_error(minus, observed, hidden).sum()) / (2 * epsilon)
                torch.testing.assert_close(change, -gradient.norm(), rtol=1e-5, atol=1e-9)

        diagnosed, _ = sample(model, observed, base, noise_h, noise_r, 4, hidden=hidden, inspect=inspect)
        counter = []
        hook = model.register_forward_hook(lambda *_: counter.append(1))
        try:
            with torch.no_grad():
                unguided, _ = sample(model, observed, base, noise_h, noise_r, 4, hidden=hidden)
                guided, _ = sample(model, observed, base, noise_h, noise_r, 4, 0.1, hidden=hidden)
        finally:
            hook.remove()
        assert len(counter) == 8
        torch.testing.assert_close(unguided, diagnosed, rtol=0, atol=0)
        assert (guided - unguided).square().mean().sqrt() > 1e-6
        assert all(p.grad is None for p in model.parameters())
