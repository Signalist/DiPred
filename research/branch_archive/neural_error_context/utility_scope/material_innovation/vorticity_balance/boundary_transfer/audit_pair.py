"""Bound whole-window complementarity between the fixed published and history points."""
import numpy as np
import pandas as pd

from acquire_poitiers import sha_file, write
from audit_boundary import ROOT
from score_coverage import compare
from score_grouped import grouped_bounds
from score_repeated import PILOT, REPEAT, earlier, scored

OUT = ROOT / "point_oracle"
ARMS = ("local_history", "published_free")
KEY = ["domain", "group", "role", "file", "boundary", "rate", "lead"]


def main():
    OUT.mkdir(exist_ok=True)
    history = pd.concat((scored(PILOT), scored(REPEAT)), ignore_index=True)
    history = history.query("checkpoint==640 & arm=='local_history'")
    free = earlier().query("arm=='published_free'")
    merge = history.groupby(KEY).mse.mean().rename(ARMS[0]).to_frame().join(
        free.groupby(KEY).mse.mean().rename(ARMS[1]), how="outer", validate="one_to_one")
    assert not merge.isna().any().any()
    assert merge.groupby(level=KEY[:-1]).size().eq(20).all()
    groups = merge.reset_index()
    q_common = groups[(groups.rate.eq(1) & groups.lead.mod(2).eq(0)) |
                      (groups.rate.eq(2) & groups.lead.le(10))]
    windows, paired = [], []
    for scope, q in (("full", groups), ("common", q_common)):
        ids = KEY[:-1]
        w = q.groupby(ids, as_index=False)[list(ARMS)].mean()
        w["oracle"] = w[list(ARMS)].min(axis=1)
        w["native_wins"] = w.published_free < w.local_history
        windows.append(w.assign(view=scope))
        for role, g in w.groupby("role"):
            f = g.assign(clock=g.rate).groupby(["domain", "group", "file", "clock"], as_index=False)[
                [*ARMS, "oracle"]].mean().melt(id_vars=["domain", "group", "file", "clock"],
                                             var_name="label", value_name="mse")
            for arm in ARMS:
                bounds, ns = grouped_bounds(f, "mse", "oracle", arm)
                for row in compare(f, "mse", "oracle", arm):
                    if row["domain"] == "macro":
                        continue
                    rate = row["rate"]
                    b = g[g.rate.eq(rate)] if rate else g
                    paired.append(dict(role=role, view=scope, groups=ns, reference=arm, candidates=len(b),
                                       native_wins=int(b.native_wins.sum()), group_lo=bounds[0, rate],
                                       group_hi=bounds[1, rate], **row))
    pd.concat(windows, ignore_index=True).to_csv(OUT / "windows.csv", index=False)
    result = pd.DataFrame(paired)
    result.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), repeated=sha_file(REPEAT / "receipt.json"),
          primary=sha_file(PILOT / "receipt.json"), true_future_role="offline whole-window diagnostic",
          matches=len(merge), new_native_denoises=0, new_confirmation_opened=0,
          products={p.name: sha_file(p) for p in OUT.glob("*.csv")}))
    columns = ["role", "view", "reference", "effect_pct", "group_lo", "group_hi", "native_wins", "candidates"]
    print(result.query("rate==0")[columns].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
