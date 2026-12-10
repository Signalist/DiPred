"""Replay archived component forecasts with their original fold weights."""

from pathlib import Path

from acquire_poitiers import sha_file
from dynamic_model import predict
from fit_diagonal_correction import AUX, aux
from fit_dynamics import OUT as DYNAMICS, SPAN, load, prepare_input, span_head
from fit_horizon_state import verify

ROOT = Path(__file__).resolve().parent
ARCHIVE = DYNAMICS / "42"
ORTHOGONAL = "orthogonal_recurrent"


class FrozenReference:
    def __init__(self, fold, receipts):
        loc = ARCHIVE / str(fold) / ORTHOGONAL
        identity = sha_file(loc / "receipt.json")
        assert identity == receipts["dynamics"]["fits"][f"{fold}/{ORTHOGONAL}"]
        self.head = load(loc, 480)
        self.span = span_head(fold, receipts["span"])
        self.prefix = aux(fold, receipts["prefix"])
        self.weights = {
            "orthogonal": sha_file(loc / "step480.pt"),
            "span": sha_file(SPAN / str(fold) / "span_trained" / "step480.pt"),
            "prefix": sha_file(AUX / str(fold) / "prefix.pt"),
        }

    def replay(self, legal):
        inputs = prepare_input(legal, self.prefix, self.span)
        orthogonal, _ = predict(self.head, inputs, ORTHOGONAL)
        return inputs.base, orthogonal


def reference_receipts():
    paths = dict(dynamics=ARCHIVE, span=SPAN, prefix=AUX)
    return (
        {name: verify(path) for name, path in paths.items()},
        {name: sha_file(path / "receipt.json") for name, path in paths.items()},
    )
