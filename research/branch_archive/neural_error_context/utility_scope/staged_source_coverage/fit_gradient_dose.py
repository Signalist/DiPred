"""Test source-only normalization of injected simulation gradient contributions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from audit_coverage import write
from causal_transport import AXES, fit
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from kinematics_data import digest

from fit_coverage import DIRECT, HERE, OUT as FIXED, SEED, evaluate, load_head

OUT=HERE/"grad_dose"
ARM="new_domain_scaled"


def scales(source):
    own=source[source.arm.eq("new_domain")][["step","geometry"]].rename(columns={"geometry":"inserted_geometry"})
    all_=source.merge(own,on="step",validate="many_to_one").assign(squared=lambda q:q.gradient_norm**2)
    by=all_.groupby(["inserted_geometry","arm"]).squared.mean().pow(.5).unstack()
    assert (by.new_domain>0).all() and by.index.to_list()==["numerical_cylinder","numerical_fsi"]
    out=(by.original/by.new_domain).rename("training_multiplier")
    by.assign(training_multiplier=out).reset_index().to_csv(OUT/"gradient_multipliers.csv",index=False)
    return out


def after(model,data,y,w,m,frame):
    results=[]
    choices=pd.read_csv(FIXED/"slot_base_risk.csv")
    chosen=choices[choices.step.isin(frame.step)]
    for j in chosen.itertuples():
        idx=torch.tensor([j.original_index,j.same_domain_index,j.new_index],device=y.device)
        pred,_,_=model(data,idx,DIRECT)
        risk=(pred-y[idx]).square().mean(AXES)/w[idx]
        for k,label in enumerate(("original","same_domain","adjusted_new_domain")):
            grads=torch.autograd.grad(risk[k],model.parameters(),retain_graph=k<2,allow_unused=True)
            norm=sum(v.square().sum() for v in grads if v is not None).sqrt()
            results.append(dict(step=j.step,inserted_geometry=j.new_domain_domain,arm=label,
                                train_loss_weight=float(1/w[idx[k]]),gradient_norm=float(norm.detach()),
                                multiplier=float(m[j.new_domain_domain]) if k==2 else 1.))
    pd.DataFrame(results).to_csv(OUT/"final_slot_gradients.csv",index=False)


def run():
    setup()
    OUT.mkdir(exist_ok=True)
    trusted(FIXED,"initial_slot_gradients.csv")
    before=pd.read_csv(FIXED/"initial_slot_gradients.csv")
    f=scales(before)
    data,y,w,schedule,held,opened,identity=load_common(FIXED)
    trusted(FIXED,"selected_source.csv")
    roster=pd.read_csv(FIXED/"selected_source.csv")
    old=len(w)-len(roster)
    adjusted=w.clone()
    adjusted[old:]/=w.new_tensor(roster.domain.map(f).to_numpy())
    assert torch.equal(adjusted[:old],w[:old])
    assert np.allclose((w[old:]/adjusted[old:]).cpu().numpy(),roster.domain.map(f).to_numpy(),rtol=3e-7)
    definition=OUT/"definition.json"
    write(definition,dict(code=digest(Path(__file__)),protocol=digest(HERE/"SCALE_PROTOCOL.md"),
                          original_source=identity,gradient_file=digest(FIXED/"initial_slot_gradients.csv"),
                          original_schedule=digest(FIXED/"new_domain_schedule.csv.gz"),updates=480,
                          multipliers=f.to_dict(),fixed_first_and_endpoint=True))
    at=OUT/ARM
    fit(at,data,y,adjusted,schedule["new_domain"],DIRECT,SEED,digest(definition))
    fitted=load_head(data,at,480)
    after(fitted,data,y,adjusted,f,before)
    times,edges=[],[]
    evaluate(ARM,data,at,held,opened,SEED,times,edges)
    pd.DataFrame(times).to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(edges,ignore_index=True).to_csv(OUT/"edges.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(Path(__file__)),fit=digest(at/"receipt.json"),definition=digest(definition),updates=480,
         new_native_denoises=0,new_confirmation_opened=0)
    print(f.to_dict(),flush=True)


if __name__=="__main__":
    run()
