"""Plot all scored physical leads at a fixed 5:2 ratio."""

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image

from fit_phase import save, trusted
from run_gradient_probe import HERE, OUT
from stage_refinement_fields import filestamp

LABELS = {
    "native": ("Native", "#788391"),
    "reference": ("Frozen strong", "#252627"),
    "mixed_detail": ("Mixed fine head", "#127f69"),
    "measured_detail": ("Measured fine head", "#594397"),
    "gradient_signed": ("Signed gradient probe", "#d34932"),
    "gradient_unsigned": ("Unsigned gradient probe", "#3786b8"),
    "cartesian_signed": ("Signed Cartesian probe", "#bd8516"),
}
TITLES = {
    "measured_original": "Original measurements",
    "original_endpoints": "Numerical, original endpoints",
    "original_middle": "Numerical, original middle origins",
    "broader_endpoints": "Numerical, broader endpoints",
    "broader_middle": "Numerical, broader middle origins",
}


def render(src, folder, labels, checkpoint=None):
    note = trusted(src, "physical_leads.csv.gz")
    data = pd.read_csv(src / "physical_leads.csv.gz", low_memory=False)
    if checkpoint is not None:
        data = data[data.checkpoint.eq(checkpoint)]
    k = ["scope", "group", "file", "seed", "arm", "lead"]
    detail = data.groupby(k).mse.mean().groupby(k[:3] + ["arm", "lead"]).mean()
    detail = detail.groupby(["scope", "arm", "lead"]).mean().unstack("arm")
    folder.mkdir(exist_ok=True)
    xy = []
    for scope, x in detail.groupby(level="scope"):
        x = x.droplevel("scope").sort_index()
        assert x.index.tolist() == list(range(1, 21))
        gain = 100*(1-x.div(x.native, axis="index"))
        for what, y, ylabel in (("mse", x, "Physical MSE"),
                                ("gain", gain, "Correction gain vs Native (%)")):
            fig, ax = plt.subplots(figsize=(10, 4), dpi=120, constrained_layout=True)
            for key, (label, color) in labels.items():
                if key not in y or (key == "measured_detail" and scope != "measured_original"):
                    continue
                z = y[key]
                assert z.notna().all()
                ax.plot(z.index, z, color=color, marker=".", ms=3, lw=1.4, label=label)
                xy.append(pd.DataFrame(dict(scope=scope, kind=what, arm=key, lead=z.index, value=z.values)))
            ax.set(xlabel="Forecast frame", ylabel=ylabel, title=TITLES[scope], xlim=(1,20))
            ax.set_xticks((1,4,8,12,16,20))
            ax.grid(axis="y", alpha=.25)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.legend(loc="best", frameon=False, fontsize=8, ncol=2)
            path = folder / f"{scope}_{what}.png"
            fig.savefig(path, dpi=120)
            plt.close(fig)
            with Image.open(path) as image:
                w, h = image.size
                assert w*2 == h*5
    records = pd.concat(xy, ignore_index=True)
    records.to_csv(folder / "plotted_points.csv", index=False)
    save(folder, source=note["products"]["physical_leads.csv.gz"], code=filestamp(__file__), points=len(records), checkpoint=checkpoint)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--bands", help="Seed folder or replication within band_fit")
    args = cli.parse_args()
    if args.bands:
        source = HERE / "band_fit" / args.bands
        bands = {k: LABELS[k] for k in ("native","reference","measured_detail","cartesian_signed")}
        bands.update(joint=("Joint neural head","#127f69"), fine=("Fine-only neural head","#d34932"),
                     fine_no_auxiliary=("Fine head without auxiliary","#3786b8"),
                     simple_refit=("SimpleRes","#8c7261"))
        render(source,source / "figures",bands,384)
    else:
        render(OUT,HERE / "figures",LABELS)
