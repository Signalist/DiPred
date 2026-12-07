"""Summarize registered forcing extremes as paired experimental conditions."""
import pandas as pd

from acquire_poitiers import sha_file, write
from prepare_piv import OUTPUT as REGISTRATION, ROOT
from run_innovations import read_json


def main():
    spec = read_json(REGISTRATION)
    mapping = pd.DataFrame(spec["source"])[["group", "file", "frequency"]]
    mapping["rank"] = mapping.groupby("group").frequency.rank().map({1.0: "low", 2.0: "high"})
    mapping["group"] = mapping.group.astype(int)
    assert mapping.groupby("group")["rank"].nunique().eq(2).all()
    score = ROOT / "score"
    lock = read_json(score / "receipt.json")
    raw = score / "physical_leads.csv.gz"
    assert lock["products"][raw.name] == sha_file(raw)
    q = pd.read_csv(raw)
    view = q.groupby(["file", "group", "rate", "arm"]).mse.mean().unstack("arm")
    final = view.reset_index().merge(mapping, on=["group", "file"], validate="many_to_one")
    assert len(final) == 16
    report = []
    for ref in ("native", "strong_state_history", "ordinary_ridge", "strict_full"):
        tab = final.assign(delta=lambda r: 100 * (1 - r.full / r[ref]))
        per_group = tab.groupby(["group", "rank", "rate"]).delta.mean().unstack("rank")
        for i, subset in ((0, final), *final.groupby("rate")):
            values = subset.groupby(["rank", "rate"])[["full", ref]].mean()
            effect = 100 * (1 - values.full / values[ref])
            pair = per_group if i == 0 else per_group.xs(i, level="rate")
            pair = pair.groupby(level="group").mean()
            report.append(dict(reference=ref, rate=i, low_pct=effect.loc["low"].mean(), high_pct=effect.loc["high"].mean(),
                low_minus_high_groups=int(pair.low.gt(pair.high).sum()), groups=len(pair)))
    output = ROOT / "frequency"
    output.mkdir(exist_ok=True)
    df = pd.DataFrame(report)
    df.to_csv(output / "summary.csv", index=False)
    final.to_csv(output / "files.csv", index=False)
    write(output / "receipt.json", dict(source=sha_file(score / "receipt.json"), registration=sha_file(REGISTRATION),
          code=sha_file(__file__), products={p.name: sha_file(p) for p in output.glob("*.csv")}))
    print(df.query("rate==0").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
