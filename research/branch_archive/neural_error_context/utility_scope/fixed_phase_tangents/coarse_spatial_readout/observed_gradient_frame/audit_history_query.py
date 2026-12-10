"""Check the two history-anchor heads through the legal packet inputs."""

import argparse
import json

import pandas as pd
import torch

from boundary_data import load_fold
from fit_dynamic import setup
from fit_history_query import DESTINATION, FEATURE, VARIANTS, config, model_for
from fit_phase import save, trusted
from matched_training import forecast
from run_gradient_probe import HERE, PREVIOUS, TRANSFER, archive
from stage_refinement_fields import filestamp

VORTICITY = HERE.parents[2]/"material_innovation"/"vorticity_balance"


def observer(record, native):
    a=dict(observed=record["x"],history=record["h"],
           rate=torch.tensor([s["rate"] for s in record["rows"]]))
    if native:
        a["native"]=record["b"]
    return a


@torch.inference_mode()
def run(output_root):
    setup()
    torch.set_num_threads(4)
    proof=trusted(output_root,"physical_leads.csv.gz")
    name=trusted(TRANSFER,"registration.csv")
    original=torch.load(archive(name,"packet_file","packet_sha256"),map_location="cpu",weights_only=True)
    audit=[]
    for j in (0,1,2):
        m,_=load_fold(j)
        pilots={"measured_original":m["held"][0]}
        for tag,rec in original.items():
            fold,scope=tag.split("/")
            if int(fold)==j:
                pilots[scope]=rec
        note=json.loads((output_root/str(j)/"receipt.json").read_text())
        old=torch.load(archive(note,"issue","issue_sha256"),map_location="cpu",weights_only=True)
        for arm in VARIANTS:
            use=arm=="history_native_fine"
            net=model_for(output_root/str(j)/arm/"step384.pt")
            for scope,f in pilots.items():
                input_fields=observer(f,use)
                if scope=="measured_original":
                    try:
                        config(dict(input_fields,future=m["held"][1]),use)
                    except ValueError:
                        pass
                    else:
                        raise AssertionError("Future fields passed the observation gate")
                ready=config(input_fields,use)
                current=forecast(net,ready,"fine",FEATURE)
                previous=old[arm][scope][384]
                torch.testing.assert_close(current,previous,rtol=4e-6,atol=8e-8)
                audit.append(dict(scope=scope,fold=j,arm=arm,windows=len(current),
                                  maximum_diff=(current-previous).abs().max().item()))
    rows=pd.DataFrame(audit)
    output=output_root/"audit"
    output.mkdir(exist_ok=True)
    rows.to_csv(output/"replay.csv",index=False)
    history_provenance = [VORTICITY/"prospective_full_band"/"issue_prospective_band.py",
                          VORTICITY/"excitation_coverage"/"replay_coverage_endpoints.py",
                          VORTICITY/"measured_source_transfer"/"issue_measured_source.py",
                          PREVIOUS/"prepare_boundary_numeric_source.py", PREVIOUS/"prepare_boundary_transfer.py"]
    save(output, audit_code=filestamp(__file__), score=proof["products"]["physical_leads.csv.gz"],
         prior_history_chain={p.name:filestamp(p) for p in history_provenance},
         rejects_future=True,difference=float(rows.maximum_diff.max()),
         reproduced_leads=int(rows.windows.sum())*20,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Independent history packet predictions",int(rows.windows.sum())*20,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=[42,7,109],default=42)
    args=cli.parse_args()
    root=DESTINATION if args.seed==42 else HERE/"history_repeat"/str(args.seed)
    run(root)
