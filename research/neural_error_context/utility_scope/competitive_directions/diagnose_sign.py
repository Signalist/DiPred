"""Truth-assisted sign and magnitude probes on exactly the same learned state predictions."""
import json

import pandas as pd
import torch

from analyze_alignment import paired
from kinematics_data import device,digest
from readout_data import batches,frozen_state
from score_directions import HERE,traces
from score_readout import fit_models


SEEDS = (42,7,109)
HELD = ("8906.h5","9562.h5")


@torch.inference_mode()
def run():
    device()
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.matmul.allow_tf32 = False
    scopes = ("all","cylinder_high")
    models = {s:{k:fit_models(s,k,1200,("strong_state",))["strong_state","aligned"][0] for k in SEEDS} for s in scopes}
    net = frozen_state()
    series = []
    parts = []
    for header,y,scale,proposal in batches("sim_validation",net):
        H,u,axes,feature = proposal["strong_state"]
        raw = (y-H).unsqueeze(-1)
        axes = torch.stack((u,axes["aligned"]),-1)
        truth = (raw*axes).mean((1,4))  # [N,4,8,2]
        bound = scale[:,0,...,0,None]
        for scope,models_by_seed in models.items():
            keep = [i for i,r in enumerate(header) if r["domain"]=="numerical_cylinder"
                    and (scope=="all" or r["file"] in HELD)]
            if not keep:
                continue
            for seed,model in models_by_seed.items():
                issued = model(feature,scale[:,0,...,0])
                sgn = issued.sign()
                oracle = truth.clamp(-bound,bound)
                best_magnitude = (truth*sgn).clamp_min(0).minimum(bound)*sgn
                zero = torch.zeros_like(issued)
                first = torch.stack((issued[...,0],zero[...,0]),-1)
                second = torch.stack((zero[...,1],issued[...,1]),-1)
                tests = dict(fixed=zero, issued=issued, sign_repair=issued.abs()*truth.sign(),
                            nonnegative_magnitude_oracle=best_magnitude, full_oracle=oracle,
                            issued_first=first,issued_second=second)
                fields={k:(raw-(v[:,None,:,:,None,:]*axes).sum(-1,keepdim=True)).squeeze(-1)[keep]
                         for k,v in tests.items()}
                metadata = [dict(header[i],seed=seed,fit_scope=scope) for i in keep]
                alive = torch.ones(len(keep),device="cuda")
                series.extend(traces(metadata,"strong_state",fields,alive))
                error = raw.squeeze(-1)
                base = error.square().mean((1,2,3,4))
                risks = {k:e.square().mean((1,2,3,4)) for k,e in fields.items()}
                torch.testing.assert_close(risks["issued"] - base[keep],
                    risks["issued_first"]+risks["issued_second"]-2*base[keep],atol=1e-8,rtol=1e-3)
                energy = (issued.square()*axes.square().mean((1,4))).mean((1,2))
                align = (issued*truth).mean((1,2))
                for idx,rec in zip(keep,metadata):
                    parts.append(dict(rec,
                        native_energy=energy[idx,0].item(),derivative_energy=energy[idx,1].item(),
                        native_alignment=align[idx,0].item(),derivative_alignment=align[idx,1].item()))
    raw = pd.DataFrame(series)
    raw.to_csv(HERE/"sign_diagnostic_leads.csv.gz",index=False)
    pd.DataFrame(parts).to_csv(HERE/"sign_diagnostic_terms.csv",index=False)
    keys=["fit_scope","role","domain","file","rate","seed","arm"]
    files = raw.groupby(keys)[["mse","dynamic","lag1","lag4"]].mean().reset_index()
    reports = []
    for scope, data in files.groupby("fit_scope"):
        for seed in (*SEEDS,"mean_risk"):
            piece=data if seed=="mean_risk" else data[data.seed.eq(seed)]
            for a in sorted(set(piece.arm)-{"fixed"}):
                for ref in ("fixed","issued"):
                    if a==ref: continue
                    for metric in ("mse","dynamic","lag1","lag4"):
                        reports.append(dict(scope=scope,seed=seed,arm=a,reference=ref,metric=metric,
                            **paired(piece,metric,"arm",a,ref)))
    pd.DataFrame(reports).to_csv(HERE/"sign_diagnostic_paired.csv",index=False)
    (HERE/"sign_diagnostic.json").write_text(json.dumps(dict(code=digest(HERE/"diagnose_sign.py"),
                              fit_modes=scopes,truth_only=True,new_native_calls=0),indent=2)+"\n")


if __name__ == "__main__":
    run()
