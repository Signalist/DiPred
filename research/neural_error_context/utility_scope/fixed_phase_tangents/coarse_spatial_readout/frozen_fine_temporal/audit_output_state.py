"""Verify held signed-state forecasts and the fixed-weight carry intervention."""

import argparse
import json

import pandas as pd
import torch

from audit_temporal import packet
from boundary_data import HALF
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import save, trusted
from issue_temporal import prepare_forecast
from matched_training import forecast
from output_state import MODES
from run_band_fit import BAND
from run_gradient_probe import archive
from run_output_state import OUT, model
from stage_refinement_fields import filestamp


@torch.inference_mode()
def run(seeds):
    setup()
    torch.set_num_threads(4)
    all_,intervention=[],[]
    for j in (0,1,2):
        m,_,_,num,_=registered_inputs(j)
        a=HALF/str(j)/"auxiliary"/"outer"
        fixed=BAND/"42"/str(j)/"fine"/"step384.pt"
        try:
            prepare_forecast(dict(packet(m["held"][0]),future=m["held"][1]),a,fixed)
        except ValueError as e:
            assert str(e).startswith("Expected only")
        else:
            raise AssertionError("Future target was accepted")
        all_fields={"measured_original":m["held"][0],**num}
        cooked={name:prepare_forecast(packet(row),a,fixed) for name,row in all_fields.items()}
        for seed in seeds:
            root=OUT/str(seed)/str(j)
            note=json.loads((root/"receipt.json").read_text())
            old=torch.load(archive(note,"issue","issue_sha256"),map_location="cpu",weights_only=True)
            for arm in MODES:
                head=model(root/arm/"step384.pt")
                for name,ready in cooked.items():
                    new=forecast(head,ready,arm,"aligned")
                    held=old[name][arm][384]
                    torch.testing.assert_close(new,held,rtol=4e-6,atol=8e-8)
                    all_.append(dict(seed=seed,fold=j,scope=name,arm=arm,windows=len(new),
                                     max_difference=(new-held).abs().max().item()))
                    if arm=="physical_carry":
                        fresh=forecast(head,ready,"physical_parallel","aligned")
                        torch.testing.assert_close(new[:,:,:1],fresh[:,:,:1],rtol=4e-6,atol=8e-8)
                        names=pd.DataFrame(all_fields[name]["rows"])[["file","group","boundary","rate"]]
                        state_diff=(new-fresh).square().mean((1,2,3,4))
                        output=(new-ready[1].cpu()).square().mean((1,2,3,4))
                        intervention.append(names.assign(seed=seed,fold=j,scope=name,
                                         carry_difference_energy=state_diff.numpy(),correction_energy=output.numpy()))
    root=HERE/("output_state_audit_"+"_".join(map(str,seeds)))
    root.mkdir(exist_ok=True)
    complete=pd.DataFrame(all_)
    complete.to_csv(root/"forecast_replay.csv",index=False)
    pd.concat(intervention,ignore_index=True).to_csv(root/"carry_dependence.csv",index=False)
    save(root,code=filestamp(__file__),issuer=filestamp(HERE/"issue_output_state.py"),
         sources=[trusted(OUT/str(seed),"physical_leads.csv.gz")["products"]["physical_leads.csv.gz"] for seed in seeds],
         reproduced_leads=20*int(complete.windows.sum()),maximum_field_difference=float(complete.max_difference.max()),
         seeds=seeds,rejects_future=True,new_native_denoises=0,new_confirmation_opened=0)
    print("Replayed signed state lead forecasts",20*int(complete.windows.sum()),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seeds",type=int,nargs="+")
    run(cli.parse_args().seeds)
