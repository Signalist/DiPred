"""Enumerate the preregistered main and isolated pressure model grids."""

from itertools import product

from .loss import BOUNDARY, TERMS

HISTORY_BRANCHES = ("CR-R", "CR-RP")
BRANCHES = ("CR0", *HISTORY_BRANCHES)
PRESSURE = {"upper": 25482, "lower": 8863}
CHECKPOINTS = (0, 50, 100, 250, 500, 750, 1000, 1500, 2000, 3000, 4000, 5000, 6000)
PREFIX = 1000
UPDATES = 6000
SPATIAL = TERMS[:2]
TEMPORAL = TERMS[2:]


def specification(branch, interior=(), boundary=(), normalization="add", mask=None):
    return dict(branch=branch, interior=list(interior), boundary=list(boundary), normalization=normalization, mask=mask)


def factorial_name(branch, bits):
    return f"{branch}-F{''.join(map(str, bits))}"


def grid():
    main = {}
    for branch in HISTORY_BRANCHES:
        for bits in product((0, 1), repeat=4):
            name = factorial_name(branch, bits)
            interior = [term for term, enabled in zip(TERMS, bits) if enabled]
            main[name] = specification(branch, interior, mask=list(bits))
        for prefix, interior in (("S", SPATIAL), ("J4", TERMS)):
            for tag, terms in (("BV", BOUNDARY[:1]), ("BA", BOUNDARY[1:]),
                               ("BOTH" if prefix == "S" else "cross-add", BOUNDARY)):
                main[f"{branch}-{prefix}-{tag}"] = specification(branch, interior, terms)
        main[f"{branch}-J4-cross-mean"] = specification(branch, TERMS, BOUNDARY, "cross_mean")
    for tag, interior, boundary in (("MSE", (), ()), ("Spatial", SPATIAL, ()),
                                    ("Temporal-in", TEMPORAL, ()), ("J4-in", TERMS, ()),
                                    ("J4-cross-add", TERMS, BOUNDARY)):
        main[f"CR0-{tag}"] = specification("CR0", interior, boundary)
    assert len(main) == 51
    return main


def mse_arm(branch):
    return "CR0-MSE" if branch == "CR0" else factorial_name(branch, (0, 0, 0, 0))


def interior_arm(branch):
    return "CR0-J4-in" if branch == "CR0" else factorial_name(branch, (1, 1, 1, 1))


def pressure_grid():
    main = grid()
    return {arm: main[arm] for branch in BRANCHES
            for arm in (mse_arm(branch), interior_arm(branch), f"{branch}-J4-cross-add")}
