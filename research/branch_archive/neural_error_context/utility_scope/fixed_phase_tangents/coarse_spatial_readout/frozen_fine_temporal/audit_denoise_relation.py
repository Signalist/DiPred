"""Verify cached-stage provenance and independently replay held velocity forecasts."""

import argparse

import pandas as pd
import torch

from audit_temporal import packet
from boundary_data import HALF
from denoise_relation import WIRING
from fine_anchor import HERE, registered_inputs
from fit_dynamic import setup
from fit_phase import save, trusted
from issue_denoise_relation import ready
from matched_training import forecast
from run_band_fit import BAND
from run_denoise_relation import WORK, CleanArchive, load_model
from run_gradient_probe import archive
from stage_refinement_fields import filestamp


@torch.inference_mode()
def run(seeds):
    setup()
    torch.set_num_threads(4)
    capture=CleanArchive()
    results,changes=[],[]
    for j in (0,1,2):
        m,_,_,n,_=registered_inputs(j)
        panels={"measured_original":m["held"][0],**n}
        f=BAND/"42"/str(j)/"fine"/"step384.pt"
        a=HALF/str(j)/"auxiliary"/"outer"
        all_issued={}
        for scope,case in panels.items():
            clean, ids=capture.read(case)
            inp=dict(packet(case),clean_stages=clean)
            if scope=="measured_original":
                try:
                    ready(dict(inp,future=m["held"][1]),a,f)
                except ValueError as e:
                    assert str(e).startswith("Expected legal")
                else:
                    raise AssertionError("Future truth reached the stage relation entry point")
            all_issued[scope]=ready(inp,a,f)
        for seed in seeds:
            root=WORK/str(seed)/str(j)
            found=trusted(root,"stage_parity.csv")
            assert found["original_capture"]==capture.capture
            p=torch.load(archive(found,"package","package_sha256"),map_location="cpu",weights_only=True)
            for arm in WIRING:
                model=load_model(root/arm/"step384.pt")
                for scope,condition in all_issued.items():
                    issued=forecast(model,condition,"attention",arm)
                    tracked=p[scope][arm][384]
                    torch.testing.assert_close(issued,tracked,rtol=4e-6,atol=8e-8)
                    results.append(dict(seed=seed,fold=j,scope=scope,arm=arm,windows=len(issued),
                                        max_difference=(issued-tracked).abs().max().item()))
                    if arm=="signed_stages":
                        for control in ("unsigned_stages","displaced_stages","physical_relation"):
                            changed=forecast(model,condition,"attention",control)
                            movement=(issued-changed).square().mean((1,2,3,4)).numpy()
                            energy=(issued-condition[1].cpu()).square().mean((1,2,3,4)).numpy()
                            row=pd.DataFrame(panels[scope]["rows"])[["file","group","rate","boundary"]]
                            changes.append(row.assign(scope=scope,fold=j,seed=seed,control=control,
                                                      change_energy=movement,predicted_correction_energy=energy))
    root=HERE/("relation_audit_"+"_".join(map(str,seeds)))
    root.mkdir(exist_ok=True)
    table=pd.DataFrame(results)
    table.to_csv(root/"forecast_replay.csv",index=False)
    pd.concat(changes,ignore_index=True).to_csv(root/"held_same_weight_dependence.csv",index=False)
    save(root,code=filestamp(__file__),issuer=filestamp(HERE/"issue_denoise_relation.py"),
         available_capture=capture.capture,replayed_leads=20*int(table.windows.sum()),
         maximum_field_difference=float(table.max_difference.max()),seeds=seeds,
         rejects_future=True,new_native_denoises=0,new_confirmation_opened=0)
    print("Stage-conditioned held forecast leads",20*int(table.windows.sum()),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds",nargs="+",type=int)
    run(p.parse_args().seeds)
