"""Check canonical and width-matched SimpleRes against independent cached-input replay."""

import argparse

import pandas as pd
import torch

from boundary_data import load_fold
from fit_dynamic import setup
from fit_matched_simple import SIMPLE, WIDTHS, architecture, forecast, normalization, pack
from fit_phase import save, trusted
from run_gradient_probe import HERE, TRANSFER, archive
from stage_refinement_fields import filestamp


@torch.inference_mode()
def run(root,checkpoints):
    setup()
    torch.set_num_threads(4)
    note = trusted(TRANSFER,"registration.csv")
    source = trusted(root,"physical_leads.csv.gz")
    data = torch.load(archive(note,"packet_file","packet_sha256"),map_location="cpu",weights_only=True)
    norm = normalization()
    report = []
    for j in (0,1,2):
        measured,_ = load_fold(j)
        pilots = {"measured_original":measured["held"][0]}
        for key,rec in data.items():
            fold,scope = key.split("/")
            if int(fold)==j:
                pilots[scope] = rec
        folder = root/str(j)
        seal = trusted(folder,"mixed_order.csv")
        cached = torch.load(archive(seal,"packet","packet_sha256"),map_location="cpu",weights_only=True)
        ready = {k:pack(v,norm) for k,v in pilots.items()}
        for arm,width in WIDTHS.items():
            model = architecture(width).eval()
            for step in checkpoints:
                p = folder/arm/f"step{step}.pt"
                proof = trusted(p.parent,p.name)
                model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
                for name,fields in ready.items():
                    before = cached[arm][step][name]
                    after = forecast(model,fields,proof["residual_scale"])
                    torch.testing.assert_close(after,before,rtol=2e-6,atol=2e-7)
                    report.append(dict(scope=name,fold=j,arm=arm,step=step,windows=len(after),
                                       maximum_difference=(after-before).abs().max().item()))
    output = pd.DataFrame(report)
    root = root/"audit"
    root.mkdir(exist_ok=True)
    output.to_csv(root/"replay.csv",index=False)
    save(root, code=filestamp(__file__), baseline_code=filestamp(HERE/"fit_matched_simple.py"),
         weights_source=source["canonical_model"], scored=source["products"]["physical_leads.csv.gz"],
         maximum_difference=float(output.maximum_difference.max()), reproduced_leads=int(output.windows.sum())*20,
         new_native_denoises=0,new_confirmation_opened=0)
    print("Replayed SimpleRes and capacity control lead forecasts",int(output.windows.sum())*20,flush=True)


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--extended",action="store_true")
    args=cli.parse_args()
    if args.extended:
        run(HERE/"matched_simple_extended",(2000,))
    else:
        run(SIMPLE,(384,768))
