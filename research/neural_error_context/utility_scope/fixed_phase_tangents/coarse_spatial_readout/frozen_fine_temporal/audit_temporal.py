"""Replay real held forecasts and compare first outputs under route interventions."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import save, trusted
from issue_temporal import prepare_forecast
from matched_training import forecast
from run_band_fit import BAND
from run_gradient_probe import archive
from run_temporal import OUT, fitted_model
from stage_refinement_fields import filestamp
from temporal_state import ARMS


def packet(fields):
    return dict(observed=fields["x"],native=fields["b"],history=fields["h"],hidden=fields["hidden"],
                rate=torch.tensor([r["rate"] for r in fields["rows"]]))


def profile(model,design,key,mode):
    q,v,s=design
    inp=(q[key][:1].contiguous(),v[:1].contiguous(),s[:1].contiguous(),mode)
    for _ in range(8):
        model(*inp)
    return inp


@torch.inference_mode()
def run(seeds):
    setup()
    torch.set_num_threads(4)
    audit, timings, matches = [], [], []
    rng=np.random.default_rng(1803)
    for fold in (0,1,2):
        measured,_,_,numerical,_=registered_inputs(fold)
        panels={"measured_original":measured["held"][0],**numerical}
        a=HALF/str(fold)/"auxiliary"/"outer"
        fine=BAND/"42"/str(fold)/"fine"/"step384.pt"
        lawful=packet(panels["measured_original"])
        try:
            prepare_forecast(dict(lawful, future=measured["held"][1]),a,fine)
        except ValueError as e:
            assert str(e).startswith("Expected only")
        else:
            raise AssertionError("Future truth passed the named-field interface")
        prepared={scope:prepare_forecast(packet(rows),a,fine) for scope,rows in panels.items()}
        for seed in seeds:
            root=OUT/str(seed)/str(fold)
            proof=trusted(root,"mixed_order.csv")
            prior=torch.load(archive(proof,"issue","issue_sha256"),map_location="cpu",weights_only=True)
            chosen={}
            for arm,(mode,key) in ARMS.items():
                model=fitted_model(root/arm/"step384.pt")
                chosen[arm]=model
                for scope,past in prepared.items():
                    field=forecast(model,past,mode,key)
                    before=prior[scope][arm][384]
                    difference=(field-before).abs().max().item()
                    torch.testing.assert_close(field,before,atol=8e-8,rtol=4e-6)
                    audit.append(dict(seed=seed,fold=fold,scope=scope,arm=arm,windows=len(field),
                                      maximum_field_difference=difference))
                    # At the first issued lead every route sees the same four copies of its legal initial state.
                    # On the same weights this isolates forward history from the effects of training the weights.
                    if key=="aligned":
                        a0=field[:,:,:1]
                        for change in ("convolution","state_one","state_four"):
                            if change==mode:
                                continue
                            other=forecast(model,past,change,key)[:,:,:1]
                            torch.testing.assert_close(a0,other,atol=8e-8,rtol=4e-6)
                            matches.append(dict(seed=seed,fold=fold,scope=scope,arm=arm,intervention=change,
                                                maximum_first_difference=(a0-other).abs().max().item()))
            if seed==42:
                inputs={arm:profile(chosen[arm],prepared["measured_original"],key,mode)
                        for arm,(mode,key) in ARMS.items()}
                torch.cuda.synchronize()
                for trial in range(32):
                    for arm in rng.permutation(list(ARMS)):
                        start=perf_counter()
                        chosen[arm](*inputs[arm])
                        torch.cuda.synchronize()
                        timings.append(dict(fold=fold,arm=arm,trial=trial,milliseconds=1e3*(perf_counter()-start)))
    rows=pd.DataFrame(audit)
    identity=pd.DataFrame(matches)
    out=HERE/("audit_"+"_".join(map(str,seeds)))
    out.mkdir(exist_ok=True)
    rows.to_csv(out/"forecast_replays.csv",index=False)
    identity.to_csv(out/"first_forward_equivalence.csv",index=False)
    if timings:
        record=pd.DataFrame(timings)
        record.to_csv(out/"runtime.csv",index=False)
        report=record.groupby("arm").milliseconds.quantile([.1,.5,.9]).unstack()
        report.to_csv(out/"runtime_quantiles.csv")
        print(report.to_string(),flush=True)
    save(out,code=filestamp(__file__),issuer=filestamp(HERE/"issue_temporal.py"),seeds=seeds,
         replayed_lead_rows=20*int(rows.windows.sum()),maximum_field_difference=float(rows.maximum_field_difference.max()),
         onset_forward_equivalence_checks=len(identity),maximum_first_difference=float(identity.maximum_first_difference.max()),
         rejects_future=True,device=torch.cuda.get_device_name(),timing_scope="batch 1 cached-input added head",
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("seeds",nargs="+",type=int)
    run(cli.parse_args().seeds)
