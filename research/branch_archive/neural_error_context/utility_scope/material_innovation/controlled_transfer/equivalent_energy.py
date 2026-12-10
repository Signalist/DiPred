"""Measure orientation at equal out-of-span energy without tuning any point forecast."""

import json

import pandas as pd
import torch

from acquire import HERE, SEEDS, paths, writes
from analyze_alignment import paired
from geometry import orthogonal_basis, square
from kinematics_data import digest


def main():
    path_p, path_y = paths()
    identity = json.loads((HERE/"target.json").read_text())
    assert digest(path_p)==identity["issued_sha256"] and digest(path_y)==identity["target_sha256"]
    pkg = torch.load(path_p, map_location="cpu", weights_only=False)
    refs = {k:v.double().flatten(1) for k,v in pkg["prediction"].items()}
    c = refs["simple_refit"]
    base = torch.load(path_y,map_location="cpu",weights_only=False)["y"].double().flatten(1)-c
    u,v = orthogonal_basis(refs["prior_final"]-c,refs["strong_state_history"]-c)

    def split(name,seed):
        d = refs[f"{name}__{seed}"]-c
        within = (d*u).sum(1,keepdim=True)*u+(d*v).sum(1,keepdim=True)*v
        return within,d-within

    measures = []
    for seed in SEEDS:
        within,signed = split("native_material",seed)
        norm = signed.norm(dim=1,keepdim=True)
        arms = dict(native_material=signed,no_out_of_span=torch.zeros_like(signed))
        for comp in ("native_parallel","native_fixed","history_material"):
            _,outside=split(comp,seed)
            assert outside.norm(dim=1).min()>1e-8
            matched=outside*(norm/outside.norm(dim=1,keepdim=True))
            assert torch.allclose(square(matched),square(signed),rtol=2e-7,atol=1e-12)
            arms[comp+"_equal_energy"]=matched
        anchor=base-within
        for arm,q in arms.items():
            remainders=torch.stack((square(anchor-q),square(q),2*(q*anchor).mean(1)),dim=1)
            for row,vals in zip(pkg["rows"],remainders.tolist()):
                measures.append(dict(row,seed=seed,arm=arm,mse=vals[0],energy=vals[1],alignment=vals[2]))
    cases=pd.DataFrame(measures)
    cases.to_csv(HERE/"equivalent_energy_windows.csv.gz",index=False)
    bycols=["file","role","domain","rate","arm"]
    files=cases.groupby(bycols)[["mse","energy","alignment"]].mean().reset_index()
    scores=[]
    for ref in sorted(set(files.arm)-{"native_material"}):
        outcome=paired(files[files.arm.isin(("native_material",ref))],"mse","arm","native_material",ref)
        scores.append(dict(reference=ref,**outcome))
    pd.DataFrame(scores).to_csv(HERE/"equivalent_energy_comparison.csv",index=False)
    writes(HERE/"equivalent_energy_receipt.json",dict(code=digest(HERE/"equivalent_energy.py"),rows=len(cases),
            issued_hash=identity["issued_sha256"],target_hash=identity["target_sha256"],
            coefficient_selected_without_targets=True,diagnostic_only=True,added_native_calls=0))


if __name__=="__main__":
    main()
