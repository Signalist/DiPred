"""Replay the two 768-update temporal models through the observed-identical entry."""


import pandas as pd
import torch

from audit_temporal import packet
from boundary_data import HALF
from extend_temporal_budget import MODES, OUT, SEED
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import save, trusted
from issue_temporal import prepare_forecast
from matched_training import forecast
from run_band_fit import BAND
from run_gradient_probe import archive
from run_temporal import fitted_model
from stage_refinement_fields import filestamp


@torch.inference_mode()
def run():
    setup()
    torch.set_num_threads(4)
    receipt=trusted(OUT,"physical_leads.csv.gz")
    rows=[]
    for j in (0,1,2):
        measured,_,_,num,_=registered_inputs(j)
        available={"measured_original":measured["held"][0],**num}
        fixed=BAND/str(SEED)/str(j)/"fine"/"step384.pt"
        aux=HALF/str(j)/"auxiliary"/"outer"
        fields={k:prepare_forecast(packet(v),aux,fixed) for k,v in available.items()}
        folder=OUT/str(j)
        r=trusted(folder,"mixed_order.csv")
        issued=torch.load(archive(r,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for arm in MODES:
            model=fitted_model(folder/arm/"step768.pt")
            for name,ready in fields.items():
                output=forecast(model,ready,arm,"aligned")
                baseline=issued[name][arm][768]
                torch.testing.assert_close(output,baseline,rtol=4e-6,atol=8e-8)
                rows.append(dict(fold=j,scope=name,arm=arm,windows=len(output),
                                 maximum_field_difference=(output-baseline).abs().max().item()))
    base=OUT/"audit"
    base.mkdir(exist_ok=True)
    table=pd.DataFrame(rows)
    table.to_csv(base/"forecast_replay.csv",index=False)
    save(base,code=filestamp(__file__),issuer=filestamp(HERE/"issue_temporal.py"),
         forecast_source=receipt["products"]["physical_leads.csv.gz"],
         independently_replayed_leads=20*int(table.windows.sum()),
         max_field_difference=float(table.maximum_field_difference.max()),
         new_native_denoises=0,new_confirmation_opened=0)
    print("Extended training budget independent held leads",20*int(table.windows.sum()),flush=True)


if __name__=="__main__":
    run()
