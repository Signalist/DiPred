"""Score all 20 physical frames with original-trajectory paired comparisons."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from probe_repeatability import ARMS, OUT, ROOT
from regime_data import CENTER, HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


NAMES = {
    "native": "Native DiPred",
    CENTER: "Released strongest forecast",
    "frozen_broad_field": "Unscaled broad direct forecast",
    "clock": "Source-fit cadence gain",
    "power": "Observed support power",
    "aligned": "Observed residual repeatability",
}


def main():
    data = checked(OUT,"physical_leads.csv.gz")
    block = checked(OUT,"directional_blocks.csv.gz")
    where = ROOT/"score"
    where.mkdir(parents=True,exist_ok=True)
    refs = ("native", "simple_refit", "strong_direct", CENTER, HISTORY, "empirical", "frozen_broad_field")
    pairs = [(a,b) for a in ARMS for b in refs]
    pairs.extend((a,"clock") for a in ARMS if a!="clock")
    pairs.extend(("aligned",b) for b in ("query","power","flipped","shifted"))
    pairs.extend((a,"power") for a in ("flipped","shifted"))
    table = comparisons(data,pairs)
    table.to_csv(where/"paired.csv",index=False)
    curves = []
    for (scope,rate), p in data[data.arm.isin(NAMES)].groupby(["scope","rate"]):
        z = p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert z.index.tolist() == list(range(1,21))
        render(z,{k:v for k,v in NAMES.items() if k in z},where/f"{scope}_{rate}")
        curves.append(z.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(where/"curves.csv",index=False)
    imgs = list(where.glob("*.png"))
    assert len(imgs)==16 and all(Image.open(p).size==(1500,600) for p in imgs)
    blocks = (block.groupby(["scope","rate","file","block","arm"],as_index=False)[
        ["gain","direction_energy","direction_alignment","oracle_gain","net_utility"]].mean()
        .groupby(["scope","rate","block","arm"],as_index=False)[
            ["gain","direction_energy","direction_alignment","oracle_gain","net_utility"]].mean())
    blocks.to_csv(where/"support_utility_by_block.csv",index=False)
    write(where/"receipt.json",dict(code=sha_file(__file__),fit=sha_file(OUT/"receipt.json"),new_native_denoises=0,
                                   new_confirmation_opened=0,
                                   products={f.name:sha_file(f) for f in where.iterdir() if f.name!="receipt.json"}))
    cols=["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    view=table.query("rate == 0 & view == 'full' & metric == 'mse' & checkpoint == 480")
    view=view[(view.arm=="aligned") | ((view.arm=="clock") & (view.reference==CENTER))]
    print(view[cols].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    main()
