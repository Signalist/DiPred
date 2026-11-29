"""Preserve the original spatial terms and expose distinct temporal ablations."""

from research.corrector_residual_optimization.model import components

TERMS = ("magnitude", "direction", "velocity", "acceleration")
BOUNDARY = ("boundary_velocity", "boundary_acceleration")


def boundary_differences(prediction, history):
    """Compute the three finite differences spanning the real window boundary."""
    assert prediction.ndim == 5 and prediction.shape == history.shape and prediction.shape[2] == 20
    penultimate, last = history.detach().unbind(dim=2)[-2:]
    first, second = prediction.unbind(dim=2)[:2]
    return first - last, first - 2 * last + penultimate, second - 2 * first + last


def boundary_values(prediction, history):
    return tuple(delta.square().mean() for delta in boundary_differences(prediction, history))


def weights_for(config, common):
    if config["normalization"] == "cross_mean":
        assert config["interior"] == list(TERMS) and config["boundary"] == list(BOUNDARY)
        return {**common, "velocity": common["velocity"] * 19 / 20,
                "acceleration": common["acceleration"] * 18 / 20,
                "boundary_velocity": common["velocity"] / 20,
                "boundary_acceleration": common["acceleration"] / 20}
    assert config["normalization"] == "add"
    weights = {term: common[term] for term in config["interior"]}
    if "boundary_velocity" in config["boundary"]:
        weights["boundary_velocity"] = common["velocity"] / 19
    if "boundary_acceleration" in config["boundary"]:
        weights["boundary_acceleration"] = common["acceleration"] / 18
    return weights


def loss_values(prediction, target, history, weights):
    values = components(prediction, target, tuple(term for term in weights if term in TERMS))
    if any(term in weights for term in BOUNDARY):
        velocity, first, second = boundary_values(prediction, history)
        if "boundary_velocity" in weights:
            values["boundary_velocity"] = velocity
        if "boundary_acceleration" in weights:
            values["boundary_acceleration"] = first + second
    return values


def objective(prediction, target, history, weights):
    values = loss_values(prediction, target, history, weights)
    return values["mse"] + sum(values[term] * weight for term, weight in weights.items())
