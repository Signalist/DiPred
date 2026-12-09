"""Render the published old-facility twenty-frame masked comparison."""

from pathlib import Path

import pandas as pd

from fit_phase import save, trusted
from stage_refinement_fields import filestamp

import plot_local as plotting


HERE=Path(__file__).resolve().parent
SOURCE=HERE/"poitiers_transfer"
OUT=SOURCE/"figures"


def run():
    trusted(SOURCE,"leads.csv.gz")
    data=pd.read_csv(SOURCE/"leads.csv.gz",low_memory=False).assign(checkpoint=384)
    plotting.OUT=OUT
    plotting.LABELS.update(ordinary_ridge=("Ordinary ridge","#64462b"),
                           expanded_motion=("Published measured motion","#706bb1"))
    OUT.mkdir(exist_ok=True)
    count=plotting.render(data,"masked",("native","frozen_direct","ordinary_ridge","expanded_motion",
                                         "direct_raw","direct_signed","direct_shifted"))
    assert count==2
    save(OUT,code=filestamp(__file__),figures=count,leads=20,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
