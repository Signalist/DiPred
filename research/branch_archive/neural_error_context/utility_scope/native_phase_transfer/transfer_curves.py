"""Render the genuine twenty physical leads on the frozen transfer panels."""

from phase_regime_data import ROOT

import pandas as pd
from PIL import Image

from analyze_alignment import render
from fit_phase import save, trusted
from kinematics_data import digest
from replay_transfer import OUT, SEEDS
from score_phase import DISPLAY


def main():
    trusted(OUT,"physical_leads.csv.gz")
    figures = OUT/"figures"
    figures.mkdir(exist_ok=True)
    source = pd.read_csv(OUT/"physical_leads.csv.gz")
    data = source[source.arm.isin(DISPLAY)].copy()
    keys = ["domain","rate","file","member","origin","arm","lead"]
    assert data.groupby(keys).seed.nunique().eq(len(SEEDS)).all()
    original = data.groupby([*keys,"seed"]).mse.mean().groupby(level=["domain","rate","file","arm","lead"]).mean()
    series = original.groupby(level=["domain","rate","arm","lead"]).mean()
    points = []
    for (domain,rate),q in series.groupby(level=["domain","rate"]):
        field = q.droplevel(["domain","rate"]).unstack("arm")
        assert field.index.tolist()==list(range(1,21)) and field.notna().all().all()
        render(field,DISPLAY,figures/f"{domain}_rate{rate}")
        points.append(field.reset_index().assign(domain=domain,rate=rate))
    pd.concat(points,ignore_index=True).to_csv(figures/"curves.csv",index=False)
    for p in figures.glob("*.png"):
        with Image.open(p) as img:
            assert img.size==(1500,600)
    save(figures,code=digest(ROOT/"transfer_curves.py"),transfer=digest(OUT/"receipt.json"),new_native_denoises=0)


if __name__=="__main__":
    main()
