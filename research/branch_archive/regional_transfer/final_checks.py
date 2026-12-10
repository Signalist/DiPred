"""Verify score identities and panel coverage; add paired, equal-member comparisons."""

import json
import numpy as np
import pandas as pd
from data import OUT, ROLES, HERE, jsonout
from queries import NAMES
from summary import bootstrap
from state_data import file_hash


def check():
    cases = []
    pairs = []
    for role in ROLES:
        gm = pd.read_csv(OUT / f"gaussian-{role}.csv.gz")
        mc = pd.read_csv(OUT / f"members-{role}.csv.gz")
        for kind, d in [("analytic", gm), ("empirical", mc)]:
            keys = ["file", "origin", "channel", "query", "arm"] + (
                ["members"] if kind == "empirical" else []
            )
            assert not d.duplicated(keys).any() and d.notna().all().all()
            assert np.allclose(d.lower + d.upper + d.cover, 1)
            assert np.allclose(d.q95 - d.q05, d.width, rtol=1e-8, atol=1e-11)
            for tag, t in [("05", 0.05), ("50", 0.5), ("95", 0.95)]:
                diff = d.truth - d["q" + tag]
                assert np.allclose(
                    d["pin" + tag],
                    np.maximum(t * diff, (t - 1) * diff),
                    rtol=1e-8,
                    atol=2e-12,
                )
            cases.append(
                dict(
                    split=role,
                    kind=kind,
                    files=d.file.nunique(),
                    windows=len(d[["file", "origin"]].drop_duplicates()),
                    score_rows=len(d),
                )
            )
        for key in [
            "truth",
            "mu",
            "sd",
            "q05",
            "q50",
            "q95",
            "pin05",
            "pin50",
            "pin95",
            "crps",
        ]:
            selected = gm[
                gm.arm.isin(["M3_task", "M3_six"]) & gm["query"].isin(NAMES[:6])
            ]
            p = selected.pivot(
                index=["file", "origin", "channel", "query"], columns="arm", values=key
            )
            assert np.allclose(p.M3_task, p.M3_six)
        for name, expected in [
            ("M3_independent", NAMES),
            ("M3_separable", NAMES),
            ("M3_joint", NAMES),
            ("M3_six", NAMES[:6] + NAMES[8:]),
            ("M3_task", NAMES[:6] + NAMES[8:]),
            ("M3_loo", NAMES[:8]),
        ]:
            assert set(gm[gm.arm == name]["query"]) == set(expected)
        for (n, c), g in mc[mc.members.isin([4, 32])].groupby(["members", "channel"]):
            q = g.groupby(["file", "query", "arm"]).crps.mean().reset_index()
            six = (
                q[q["query"].isin(NAMES[:6])]
                .groupby(["file", "arm"])
                .crps.mean()
                .reset_index()
                .assign(query="six_means")
            )
            for name, a in pd.concat([q, six]).groupby("query"):
                mat = a.pivot(index="file", columns="arm", values="crps")
                for alt in ["M3_separable", "M3_joint", "M3_six"]:
                    if alt in mat:
                        pairs.append(
                            dict(
                                split=role,
                                members=n,
                                channel=c,
                                query=name,
                                **bootstrap(mat, "native", alt),
                            )
                        )
    pd.DataFrame(pairs).to_csv(OUT / "member-paired.csv", index=False)
    pd.DataFrame(cases).to_csv(OUT / "evaluation-counts.csv", index=False)
    assert all(
        (OUT / name).exists()
        for name in [
            "provenance.json",
            "costs.json",
            "dense-projection-check.csv",
            "point-gate.json",
        ]
    )
    proof = json.loads((OUT / "provenance.json").read_text())
    for f, h in proof["new_weights"].items():
        assert file_hash(OUT / f) == h
    assert (
        proof["competitive_point_reconciled"]
        and proof["old_central_4_laws_and_native_4_32"]
    )
    print("all unique cases and registered targets validated", cases)


if __name__ == "__main__":
    check()
