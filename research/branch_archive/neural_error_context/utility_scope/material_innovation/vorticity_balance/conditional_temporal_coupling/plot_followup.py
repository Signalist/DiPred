"""Write complete 20-frame physical curves for the follow-up held-out experiments."""

from pathlib import Path

import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from fit_measured_scope import OUT as BASE
from score_components import checked

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"figures"
NAMES = {
    "native":"Native DiPred","simple_refit":"SimpleRes","fixed_direct":"Frozen direct corrector",
    "scale_signed":"Activity-coordinate corrector","ordinary_ridge":"Ordinary ridge",
    "ordinary_ridge_mean_signed_dynamic":"Ridge mean + corrected dynamics",
    "signed_mean_ordinary_ridge_dynamic":"Corrected mean + ridge dynamics",
    "covariance_oriented":"Oriented lag covariance","covariance_spectrum":"Covariance spectrum control",
    "covariance_motion":"Matched motion covariance","recurrent_oriented":"Recurrent relation",
    "parallel_oriented":"Parallel relation","recurrent_motion":"Recurrent motion control",
    "mixed_node_signed":"Mixed-source signed dynamic","mixed_node_motion":"Mixed-source motion dynamic",
    "mixed_direct_blank":"Mixed-source direct, masked",
    "mixed_direct_motion":"Mixed-source direct, motion",
}


def build(name,paths,arms,references):
    selected = []
    for i,p in enumerate(paths):
        r = checked(p,"physical_leads.csv.gz")
        chosen = arms if i==0 else references
        selected.append(r[r.arm.isin(chosen) & r.checkpoint.isin((0,480))])
    full = pd.concat(selected,ignore_index=True)
    dest = OUT/name
    dest.mkdir(parents=True,exist_ok=True)
    results = []
    for (scope,rate),group in full.groupby(["scope","rate"]):
        frame = group.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert frame.index.tolist()==list(range(1,21))
        render(frame,{a:NAMES[a] for a in frame},dest/f"{scope}_{rate}")
        results.append(frame.reset_index().assign(scope=scope,rate=rate))
    pd.concat(results,ignore_index=True).to_csv(dest/"curves.csv",index=False)
    plots = list(dest.glob("*.png"))
    assert len(plots)==8 and all(Image.open(p).size==(1500,600) for p in plots)
    write(dest/"receipt.json",dict(code=sha_file(__file__),
          inputs={str(p.relative_to(ROOT.parent)):sha_file(p/"receipt.json") for p in paths},
          new_native_denoises=0,new_confirmation_opened=0,
          products={p.name:sha_file(p) for p in (*plots,dest/"curves.csv")}))


if __name__=="__main__":
    base = BASE/"42"
    refs = ("native","simple_refit")
    build("mean_exchange",(ROOT/"mean_exchange",base),
          ("scale_signed","ordinary_ridge","ordinary_ridge_mean_signed_dynamic","signed_mean_ordinary_ridge_dynamic"),refs)
    build("cross_covariance",(ROOT/"cross_covariance"/"42",base),
          ("covariance_oriented","covariance_spectrum","covariance_motion","fixed_direct"),refs)
    build("covariance_transfer",(ROOT/"covariance_transfer",base),
          ("recurrent_oriented","parallel_oriented","recurrent_motion","fixed_direct"),refs)
    build("coverage",(ROOT/"coverage",ROOT/"fit"/"42",base),
          ("mixed_node_signed","mixed_node_motion","mixed_direct_blank","mixed_direct_motion"),
          (*refs,"fixed_direct"))
