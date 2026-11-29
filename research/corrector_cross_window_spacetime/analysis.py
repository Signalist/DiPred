"""Calculate physical paired effects for the complete registered contrasts."""

from itertools import combinations, product

import numpy as np

from research.corrector_transfer_diagnosis.development import keyed_table

from .loss import TERMS
from .matrix import BRANCHES, HISTORY_BRANCHES, factorial_name, interior_arm, mse_arm
from .protocol import OUT
from .scoring import interval, paired


def vector(cells, scope, policy, arm, tracks, lead=None):
    values = cells[scope, policy, arm]
    assert set(values) == set(tracks)
    return np.array([values[k].mean() if lead is None else values[k][lead-1] for k in tracks])


def contrast_rows(book, frozen):
    cells = book.track_cells
    scopes = sorted({(scope, policy) for scope, policy, arm in cells})
    results, boundary, factorial, removal, interact, leads = [], [], [], [], [], []
    for scope, policy in scopes:
        names = {arm for s, p, arm in cells if (s, p) == (scope, policy)}
        tracks = sorted(cells[scope, policy, "Native"])
        compare = lambda a, lead=None: vector(cells, scope, policy, a, tracks, lead)
        identity = dict(split=scope, policy=policy)

        def add(endpoint, arm, control, collections, detail=False):
            if {arm, control} <= names:
                row = dict(identity, endpoint=endpoint, arm=arm, control=control, **paired(compare(arm), compare(control)))
                for dest in collections:
                    dest.append(row)
                if detail:
                    for lead in range(1, 21):
                        leads.append(dict(identity, endpoint=endpoint, arm=arm, control=control, lead=lead,
                                          **paired(compare(arm, lead), compare(control, lead))))

        for branch in BRANCHES:
            joint = interior_arm(branch)
            cross = f"{branch}-J4-cross-add"
            mse = mse_arm(branch)
            add("P1", joint, mse, (results,), True)
            add("P5", cross, joint, (results, boundary), True)
            add("P7", cross, "Native", (results,), True)
            add("P7-own-MSE", cross, mse, (results,), True)
            if branch not in HISTORY_BRANCHES:
                continue
            for tag, arm, base in (
                    ("P3", "J4-BV", "F1111"), ("P4", "J4-BA", "F1111"),
                    ("add-BA", "J4-cross-add", "J4-BV"), ("add-BV", "J4-cross-add", "J4-BA"),
                    ("boundary-only", "S-BOTH", "F1100"), ("P6", "J4-cross-add", "S-BOTH"),
                    ("normalization", "J4-cross-mean", "J4-cross-add"), ("boundary-only-BV", "S-BV", "F1100"),
                    ("boundary-only-BA", "S-BA", "F1100")):
                add(tag, f"{branch}-{arm}", f"{branch}-{base}", (results, boundary), True)
            all_cells = list(product((0, 1), repeat=4))
            if all(factorial_name(branch, bits) in names for bits in all_cells):
                for term in range(4):
                    bits = [int(i != term) for i in range(4)]
                    add(f"P2-{TERMS[term]}", factorial_name(branch, bits), joint, (results, removal))
                    singleton = [int(i == term) for i in range(4)]
                    add(f"single-{TERMS[term]}", factorial_name(branch, singleton), mse, (results, removal))
                for order in range(1, 5):
                    for term_ids in combinations(range(4), order):
                        # Alternate signed differences averaged over the complementary design factors.
                        delta = sum(((-1)**(1+sum(1-bits[i] for i in term_ids))) * compare(factorial_name(branch, bits))
                                    for bits in all_cells) / (2**(4-order))
                        factorial.append(dict(identity, branch=branch, order=order,
                                              effect="+".join(TERMS[i] for i in term_ids), **interval(delta)))
        if {"CR0-J4-in", "CR-R-F1111", "CR0-J4-cross-add", "CR-R-J4-cross-add"} <= names:
            add("P8-history-in", "CR-R-F1111", "CR0-J4-in", (results,), True)
            add("P8-history-cross", "CR-R-J4-cross-add", "CR0-J4-cross-add", (results,), True)
            for lead in (None, *range(1, 21)):
                inside = compare("CR0-J4-in", lead)-compare("CR-R-F1111", lead)
                cross = compare("CR0-J4-cross-add", lead)-compare("CR-R-J4-cross-add", lead)
                interact.append(dict(identity, lead=lead, history_gain_in=float(inside.mean()),
                                     history_gain_cross=float(cross.mean()), **interval(cross-inside)))
        for name in ("F0000", "F1111", "J4-cross-add"):
            add("P9", f"CR-RP-{name}", f"CR-R-{name}", (results,), True)
        primary = frozen["selections"]["extended"]["arm"]
        for reference in ("Native", "S3", "B", "I0_MSE_500", "IB_EN", "ID_TM2", "AE0_EN", "AE1_EN", "CR-E", "CR-RE"):
            add("P10", primary, reference, (results,), True)
        for name in sorted(names):
            if name.startswith("CR") and name not in ("CR-E", "CR-RE"):
                branch = next(b for b in sorted(BRANCHES, key=len, reverse=True) if name.startswith(b+"-"))
                add("P7-all", name, "Native", (), True)
                add("P7-all-own-MSE", name, mse_arm(branch), (), True)
    for name, rows in (("contrasts", results), ("boundary_ablation", boundary), ("factorial_effects", factorial),
                       ("loss_ablation", removal), ("input_boundary_interactions", interact), ("lead_contrasts", leads)):
        keyed_table(OUT / f"{name}.csv", rows)
    keyed_table(OUT / "factorial_scores.csv", [r for r in book.scores if r["arm"].rsplit("-", 1)[-1]
                                             in {f"F{''.join(map(str, bits))}" for bits in product((0, 1), repeat=4)}])
    return results
