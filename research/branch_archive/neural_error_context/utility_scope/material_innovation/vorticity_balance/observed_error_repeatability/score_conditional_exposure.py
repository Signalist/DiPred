"""Score each learned increment against identical-data and frozen competitors."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from conditional_exposure import ARMS,OUT,ROOT
from coverage_directions import ROOT_OUT as DIRECTION_FITS
from regime_data import CENTER,HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


NAMES = {
    "native": "Native DiPred",
    CENTER: "Released strongest forecast",
    HISTORY: "Strict history",
    "source_base": "Source-fit cadence gain",
    "source_history": "Source-fit two-direction history control",
    "exposure_signed": "Learning with signed support",
    "exposure_power": "Learning with support power",
    "power_only_direction": "Learning with direction power",
}


def run(seeds):
    rows,receipts = [],{}
    for seed in seeds:
        f = OUT/str(seed)
        d = DIRECTION_FITS/str(seed)
        p = checked(f,"physical_leads.csv.gz")
        q = checked(d,"physical_leads.csv.gz")
        fixed = q[q.arm.isin(("source_base","source_history"))].assign(checkpoint=0)
        rows.extend((p,fixed))
        receipts[str(seed)] = dict(neural=sha_file(f/"receipt.json"),fixed=sha_file(d/"receipt.json"))
    data = pd.concat(rows,ignore_index=True)
    pairs = [(a,b) for a in ARMS for b in (CENTER,HISTORY,"native","simple_refit","strong_direct","empirical",
                                         "frozen_broad_field","source_base","source_history")]
    pairs.extend(("exposure_signed",b) for b in ARMS if b!="exposure_signed")
    pairs.extend(("exposure_power",b) for b in ("seed_signed","power_only_direction"))
    table = comparisons(data,pairs)
    where = ROOT/"neural_score"/"_".join(map(str,seeds))
    where.mkdir(parents=True,exist_ok=True)
    table.to_csv(where/"paired.csv",index=False)
    examples = []
    for (scope,rate), p in data[data.arm.isin(NAMES)&data.checkpoint.isin((0,480))].groupby(["scope","rate"]):
        z = p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert z.index.tolist() == list(range(1,21))
        render(z,{k:v for k,v in NAMES.items() if k in z},where/f"{scope}_{rate}")
        examples.append(z.reset_index().assign(scope=scope,rate=rate))
    pd.concat(examples,ignore_index=True).to_csv(where/"curves.csv",index=False)
    images = list(where.glob("*.png"))
    assert len(images)==16 and all(Image.open(p).size==(1500,600) for p in images)
    write(where/"receipt.json",dict(code=sha_file(__file__),fits=receipts,new_native_denoises=0,new_confirmation_opened=0,
                                    products={p.name:sha_file(p) for p in where.iterdir() if p.name!="receipt.json"}))
    cols=["scope","checkpoint","arm","reference","effect_pct","file_lo","file_hi"]
    selected=table.query("rate==0 & view=='full' & metric=='mse'")
    selected=selected[(selected.arm=="exposure_signed") & selected.reference.isin((*ARMS,CENTER,"source_base","source_history"))]
    print(selected[cols].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds",nargs="+",default=[42],type=int)
    run(cli.parse_args().seeds)
