"""Recover stricter archived measured controls at identical source windows."""
import pandas as pd

from acquire_poitiers import sha_file, write
from audit_boundary import ROOT
from run_innovations import read_json
from score_coverage import compare
from score_grouped import grouped_bounds, table
from score_repeated import PILOT, REPEAT, scored

OUT = ROOT / "release_compare"
LEGACY = ROOT.parent / "cross_cadence_state" / "score"
TARGET = ROOT.parent / "independent_cylinder" / "modality_target.json"
KEY = ["file", "group", "rate", "boundary", "lead"]


def main():
    OUT.mkdir(exist_ok=True)
    stamp = read_json(LEGACY / "receipt.json")
    assert stamp["targets"]["measured"]["target_receipt"] == sha_file(TARGET)
    r = scored(LEGACY).query("modality=='measured'")
    q = table(pd.concat((scored(PILOT), scored(REPEAT)), ignore_index=True), 640).query("role=='measured'")
    old_native = r.query("arm=='native'").groupby(KEY).mse.mean()
    new_native = q.query("label=='native'").set_index(KEY).mse
    np = pd.concat((old_native, new_native), axis=1)
    native_gap = (np.iloc[:, 0] - np.iloc[:, 1]).abs()
    assert len(native_gap) == 1280 and native_gap.notna().all() and native_gap.max() < 1e-8
    rows = []
    for mode, points in (("full", q), ("common", q[(q.rate.eq(1) & q.lead.mod(2).eq(0)) |
                                                   (q.rate.eq(2) & q.lead.le(10))])):
        for a in ("local_native", "local_history"):
            for b in ("frozen_base", "zero_base"):
                p = points[points.label.eq(a)].set_index(KEY).mse.rename(a).to_frame()
                if mode == "full":
                    expected = r[r.arm.eq(b)].groupby(KEY).mse.mean().rename(b)
                else:
                    shared = r[(r.rate.eq(1) & r.lead.mod(2).eq(0)) | (r.rate.eq(2) & r.lead.le(10))]
                    expected = shared[shared.arm.eq(b)].groupby(KEY).mse.mean().rename(b)
                joined = p.join(expected, how="outer", validate="one_to_one")
                assert not joined.isna().any().any()
                f = (joined.groupby(level=["file", "group", "rate"]).mean().reset_index().rename(columns={"rate": "clock"})
                       .melt(id_vars=["file", "group", "clock"], var_name="label", value_name="mse")
                       .assign(domain="real_controlled_cylinder"))
                bounds, n = grouped_bounds(f, "mse", a, b)
                for row in compare(f, "mse", a, b):
                    if row["domain"] == "macro":
                        continue
                    j = row["rate"]
                    rows.append(dict(view=mode, arm=a, reference=b, groups=n, group_lo=bounds[0, j],
                                     group_hi=bounds[1, j], **row))
    result = pd.DataFrame(rows)
    result.to_csv(OUT / "paired.csv", index=False)
    write(OUT / "receipt.json", dict(code=sha_file(__file__), old_score=sha_file(LEGACY / "receipt.json"),
          target=sha_file(TARGET), rows=len(result), native_lead_pairs=len(native_gap), max_native_mse_delta=float(native_gap.max()),
          new_native_denoises=0, products={"paired.csv": sha_file(OUT / "paired.csv")}))
    print(result.query("rate==0")[["view", "arm", "reference", "effect_pct", "group_lo", "group_hi",
                                  "candidate_mse", "reference_mse"]].round(7).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
