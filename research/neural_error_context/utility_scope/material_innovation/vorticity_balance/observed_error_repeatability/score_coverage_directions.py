"""Compare additional matched directions in prediction and future-only projection separately."""
import argparse

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from coverage_directions import ROOT_OUT, SECOND
from regime_data import CENTER, HISTORY
from score_components import checked
from score_orthogonal_confidence import comparisons


NAMES = {
    "native": "Native DiPred",
    CENTER: "Released strongest forecast",
    "frozen_broad_field": "Frozen broad direct forecast",
    "source_base": "Source-fit cadence gain",
    "source_excitation": "Additional excitation direction",
    "source_initialization": "Additional seed direction",
    "source_history": "Additional history direction",
}


def main(seeds):
    issued,dynamics,proof = [],[],{}
    for seed in seeds:
        p=ROOT_OUT/str(seed)
        issued.append(checked(p,"physical_leads.csv.gz"))
        dynamics.append(checked(p,"truth_only_leads.csv.gz"))
        proof[str(seed)] = sha_file(p/"receipt.json")
    data = pd.concat(issued,ignore_index=True)
    upper = pd.concat(dynamics,ignore_index=True)
    dest = ROOT_OUT/"score"/"_".join(map(str,seeds))
    dest.mkdir(parents=True,exist_ok=True)
    live = [f"source_{k}" for k in SECOND]
    refs = (CENTER,HISTORY,"native","simple_refit","strong_direct","empirical","frozen_broad_field")
    tested = [(a,b) for a in ("source_base",*live) for b in refs]
    tested.extend((a,"source_base") for a in live)
    tested.extend(("source_excitation",a) for a in live if a!="source_excitation")
    predictions = comparisons(data,tested)
    predictions.to_csv(dest/"paired.csv",index=False)
    diagnostic = [f"truth_{k}" for k in SECOND]
    upper_pairs = [(a,b) for a in ("truth_base",*diagnostic) for b in (CENTER,"truth_base") if a!=b]
    upper_pairs.extend(("truth_excitation",a) for a in diagnostic if a!="truth_excitation")
    oracle = comparisons(upper,upper_pairs)
    oracle.to_csv(dest/"future_only_paired.csv",index=False)
    curves = []
    for (scope,rate), p in data[data.arm.isin(NAMES)].groupby(["scope","rate"]):
        z = p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert z.index.tolist() == list(range(1,21))
        render(z,{k:v for k,v in NAMES.items() if k in z},dest/f"{scope}_{rate}")
        curves.append(z.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    images = list(dest.glob("*.png"))
    assert len(images)==16 and all(Image.open(p).size==(1500,600) for p in images)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=proof, new_native_denoises=0,new_confirmation_opened=0,
                                   products={p.name:sha_file(p) for p in dest.iterdir() if p.name!="receipt.json"}))
    cols=["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]
    for table in (predictions,oracle):
        view = table.query("rate==0 & view=='full' & metric=='mse' & checkpoint==480")
        is_anchor = view.reference.isin((CENTER,"source_base","truth_base"))
        from_pair = view.arm.isin(("source_excitation","truth_excitation"))
        print(view[is_anchor|from_pair][cols].round(6).to_string(index=False),flush=True)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",default=[42],type=int)
    main(parser.parse_args().seeds)
