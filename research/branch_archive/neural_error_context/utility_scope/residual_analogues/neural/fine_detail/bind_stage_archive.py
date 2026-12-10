"""Verify whether archived same-trajectory features join the measured issue bank."""

import json

import pandas as pd
import torch

from fit_material import set_device
from kinematics_data import digest
from revision_data import load_roles
from state_data import CACHE, OUT as NATIVE, file_hash, unpack
from visible_contrast import HERE

OUT=HERE/"stage_binding"
ROLES=("fit","source_selection")


@torch.inference_mode()
def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    bank,meta,archive=load_roles(ROLES,["x","y","native"])
    lock=json.loads((NATIVE/"cache.json").read_text())
    assert lock["sampler"]==[99,66,33,0]
    mean=torch.as_tensor(lock["normalization"]["mean"]).reshape(2,1,1,1)
    std=torch.as_tensor(lock["normalization"]["std"]).reshape(2,1,1,1)
    observations=[]
    summaries={}
    for role in ROLES:
        path=CACHE/(role+".pt")
        ident=file_hash(path)
        assert ident==lock["splits"][role]["cache"]
        # This repository-generated legacy archive stores metadata with the tensors.
        saved=torch.load(path,map_location="cpu",weights_only=False)
        assert saved["rows"]==lock["splits"][role]["rows"] and saved["f"].shape[-1]==320
        register=pd.DataFrame(saved["rows"]).assign(stage_index=lambda d:d.index)
        using=meta[meta.role.eq(role)].assign(bank_index=lambda d:d.index)
        keys=["file","origin"]
        together=using.merge(register[[*keys,"stage_index"]],on=keys,how="left",validate="one_to_one")
        for row in together.itertuples():
            if pd.isna(row.stage_index):
                observations.append(dict(role=role,file=row.file,origin=row.origin,shift=row.shift,binding="no_archived_stage"))
                continue
            old=int(row.stage_index)
            index=int(row.bank_index)
            b=saved["b"][old]
            field_matches={k:torch.equal(saved[k][old],bank[k][index].cpu()) for k in ("x","y")}
            normalized=unpack(saved["f"][old:old+1,...,32:64])[0]*std+mean
            self_check=float((normalized-b).abs().max())
            native_gap=float((bank["native"][index].cpu()-b).abs().max())
            assert self_check<2e-6
            state="verified_context_target_and_native" if all(field_matches.values()) and native_gap<2e-4 else "ineligible_forecast_or_field"
            observations.append(dict(role=role,file=row.file,origin=row.origin,shift=row.shift,binding=state,
                                     exact_x=field_matches["x"],exact_y=field_matches["y"],native_velocity_difference=native_gap,
                                     packed_native_reproduction_max=self_check))
        summaries[role]=dict(archived_sha256=ident,archived_windows=len(register),issued_windows=len(using))
    t=pd.DataFrame(observations)
    assert len(t)==138 and not t.duplicated(["role","file","origin"]).any()
    t.to_csv(OUT/"matched_windows.csv",index=False)
    tallies=t.groupby(["role","binding"]).size().rename("windows").reset_index()
    tallies.to_csv(OUT/"coverage.csv",index=False)
    receipt=dict(code=digest(HERE/"bind_stage_archive.py"),native_manifest=digest(NATIVE/"cache.json"),archives=summaries,
                 issued_identity=archive,coverage=tallies.to_dict("records"),native_calls=0,independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(tallies.to_string(index=False),flush=True)


if __name__=="__main__":
    main()
