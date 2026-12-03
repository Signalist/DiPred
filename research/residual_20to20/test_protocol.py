import pytest
import torch

from research.residual_20to20.data import roles
from research.residual_20to20.predict import forecast


def test_public_forecast_uses_one_backbone_call_and_only_observed_frames():
    calls = []
    observed = torch.randn(2, 2, 20, 32, 64)

    def native(initial):
        calls.append(initial.clone())
        return 2 * initial

    def model(initial, history, base):
        assert torch.equal(initial, observed)
        assert torch.equal(history, observed)
        assert torch.equal(base, 2 * observed)
        return initial

    result = forecast(native, model, observed, 0., 1.)
    assert len(calls) == 1 and torch.equal(calls[0], observed)
    assert torch.equal(result, 3 * observed)
    with pytest.raises(ValueError, match='exactly 20'):
        forecast(native, model, observed[:, :, :-1], 0., 1.)
    assert len(calls) == 1


def test_fit_selection_assessment_roles_separate_reynolds_groups_and_files():
    groups = roles()
    assert [len(rs) for rs in groups.values()] == [41, 5, 12]
    for field in ('file', 'group'):
        sets = [{r[field] for r in rs} for rs in groups.values()]
        assert len(set.union(*sets)) == sum(map(len, sets))
