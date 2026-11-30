"""Apply all regularizers to the released velocity field."""
import torch

from research.corrector_consistency.model import spatial, temporal


def terms(residual, target, native, truth, anchor):
    # Native, truth and the observed anchor are supplied in the same scaled
    # physical coordinates. Only the residual head receives derivatives.
    field = native.detach() + residual
    spatial_terms = spatial(field, truth.detach())
    joined = torch.cat((anchor.detach(), field), dim=2)
    first, second = temporal(joined)
    return {
        "mse": (residual - target.detach()).square().mean(),
        "magnitude": spatial_terms["magnitude"].mean(),
        "direction": spatial_terms["direction"].mean(),
        "velocity": first[:, :, 1:].square().mean(),
        "acceleration": second.square().mean(),
    }


def verify():
    old = torch.arange(1., 21.).view(1, 1, 20, 1, 1)
    anchor = old[:, :, -2:].expand(1, 2, 2, 2, 2).clone().requires_grad_()
    field = (old + 20).expand(1, 2, 20, 2, 2).clone()
    native = (field - 3).requires_grad_()
    residual = torch.full_like(field, 3.).requires_grad_()
    truth = field.clone().requires_grad_()
    values = terms(residual, field-native.detach(), native, truth, anchor)
    assert values["mse"] == 0 and values["velocity"] == 1 and values["acceleration"] == 0
    shifted = terms(residual + 2, field-native.detach(), native, truth, anchor)
    assert torch.isclose(shifted["velocity"], torch.tensor(1.4))
    assert torch.isclose(shifted["acceleration"], torch.tensor(.4))
    grads = torch.autograd.grad(sum(shifted.values()), (residual,native,truth,anchor), allow_unused=True)
    assert torch.isfinite(grads[0]).all() and all(g is None for g in grads[1:])
    sp = spatial(field, truth)
    for key in ("magnitude", "direction"):
        assert torch.equal(values[key], sp[key].mean())
    return dict(causal_anchor=True, first_differences=20, second_differences=20,
                final_field_spatial=True, frozen_native_and_anchor=True)
