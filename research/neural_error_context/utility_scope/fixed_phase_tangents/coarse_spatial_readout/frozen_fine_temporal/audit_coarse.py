"""Replay centered-coarse forecasts through the legal cached-input interface."""

import argparse
import json

import pandas as pd
import torch

from audit_temporal import packet
from boundary_data import HALF
from coarse_temporal import ARMS
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import save
from issue_temporal import prepare_forecast
from matched_training import forecast
from run_band_fit import BAND
from run_coarse_temporal import OUT, components, load
from run_gradient_probe import archive
from stage_refinement_fields import filestamp


@torch.inference_mode()
def run(seeds):
    setup()
    torch.set_num_threads(4)
    rows=[]
    for j in (0,1,2):
        m,_,_,numerical,_=registered_inputs(j)
        views={"measured_original":m["held"][0],**numerical}
        a=HALF/str(j)/"auxiliary"/"outer"
        fixed=BAND/"42"/str(j)/"fine"/"step384.pt"
        try:
            prepare_forecast(dict(packet(views["measured_original"]),future=m["held"][1]),a,fixed)
        except ValueError as e:
            assert str(e).startswith("Expected only")
        else:
            raise AssertionError("Future field entered the observed-only packet")
        available={k:prepare_forecast(packet(f),a,fixed) for k,f in views.items()}
        for seed in seeds:
            root=OUT/str(seed)/str(j)
            note=json.loads((root/"receipt.json").read_text())
            issued=torch.load(archive(note,"issue","issue_sha256"),map_location="cpu",weights_only=True)
            for arm,(_,zero) in ARMS.items():
                model=load(root/arm/"step384.pt")
                for scope,ready in available.items():
                    check=forecast(model,ready,arm,"aligned")
                    base=issued[scope][arm][384]
                    torch.testing.assert_close(check,base,rtol=4e-6,atol=8e-8)
                    means,_,_=components(check-ready[1].cpu(),zero)
                    rows.append(dict(seed=seed,fold=j,arm=arm,scope=scope,windows=len(base),
                        max_field_diff=(check-base).abs().max().item(),max_coarse_mean=means.abs().max().item()))
    table=pd.DataFrame(rows)
    root=HERE/("coarse_audit_"+"_".join(map(str,seeds)))
    root.mkdir(exist_ok=True)
    table.to_csv(root/"replay.csv",index=False)
    save(root,code=filestamp(__file__),issuer=filestamp(HERE/"issue_coarse.py"),seeds=seeds,
         sources=[filestamp(OUT/str(s)/"receipt.json") for s in seeds],
         replayed_leads=int(table.windows.sum())*20,maximum_field_difference=float(table.max_field_diff.max()),
         new_confirmation_opened=0,new_native_denoises=0,rejects_future=True)
    print("Independent coarse forecast leads",int(table.windows.sum())*20,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds",type=int,nargs="+")
    run(p.parse_args().seeds)
