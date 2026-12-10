"""Fit the substitute deployment models and replay the registered Native fields."""

from fit_dynamic import setup
from fit_phase import trusted
from fit_substitute import ARMS, OUT, run
from issue_anchor import data
from replay_substitute import main as replay
from train_scalar import FROZEN


if __name__=="__main__":
    setup()
    r,raw,stamp=data("source")
    try:
        run(r,raw,stamp,"deployment")
    except KeyError as failure:
        if failure.args!=("native",):
            raise
        for arm in ARMS:
            trusted(OUT/str(FROZEN)/"deployment"/arm,"step480.pt")
        replay()
