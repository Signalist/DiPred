"""Load verified archived clean predictions from the same native forecast."""

import json
from pathlib import Path

import pandas as pd
import torch

from bind_stage_archive import OUT as BINDING
from fit_material import set_device
from kinematics_data import digest
from revision_data import load_roles
from revision_refs import compare_simple
from state_data import CACHE, OUT as NATIVE, file_hash, unpack

HERE=Path(__file__).resolve().parent
ROLES=("fit","source_selection")
FIELD_KEYS=("x","y","native","simple_refit","ordinary_logit","strong_direct","strong_state_history","linear","empirical","ordinary_ridge")


@torch.inference_mode()
def matching_bank():
    set_device()
    bank,records,origin=load_roles(ROLES,FIELD_KEYS)
    index=records.assign(bank_row=records.index)
    bound=pd.read_csv(BINDING/"matched_windows.csv")
    bound=bound[bound.binding.eq("verified_context_target_and_native")]
    identity=json.loads((BINDING/"receipt.json").read_text())
    meta=json.loads((NATIVE/"cache.json").read_text())
    assert meta["sampler"]==[99,66,33,0] and identity["native_manifest"]==digest(NATIVE/"cache.json")
    assert index.groupby("role").file.nunique().to_dict()=={"fit":31,"source_selection":15}
    assert set(index[index.role.eq("fit")].file).isdisjoint(index[index.role.eq("source_selection")].file)
    at=[]
    bundles=[]
    verifier=[]
    clean_labels=(66,33,0)
    for role in ROLES:
        select=index[index.role.eq(role)].merge(bound[bound.role.eq(role)][["file","origin"]],on=["file","origin"],validate="one_to_one")
        path=CACHE/(role+".pt")
        assert file_hash(path)==identity["archives"][role]["archived_sha256"]==meta["splits"][role]["cache"]
        archived=torch.load(path,map_location="cpu",weights_only=False)
        tab=pd.DataFrame(archived["rows"]).assign(stage_row=lambda x:x.index)
        match=select.merge(tab[["file","origin","stage_row"]],on=["file","origin"],validate="one_to_one")
        old=match.stage_row.to_numpy()
        new=match.bank_row.to_numpy()
        assert len(match)==len(select) and match["shift"].eq(0).all()
        for field in ("x","y"):
            assert torch.equal(archived[field][old],bank[field][new].cpu())
        packed=archived["f"][old].cuda()
        assert packed.shape[-1]==320
        mean=packed.new_tensor(meta["normalization"]["mean"]).reshape(1,2,1,1,1)
        std=packed.new_tensor(meta["normalization"]["std"]).reshape(1,2,1,1,1)
        stages={}
        for stage,column in zip(clean_labels,(4,6,8)):
            stages[stage]=unpack(packed[...,32*column:32*(column+1)])*std+mean
        by_window=(stages[0]-bank["native"][new]).abs().flatten(1).amax(1)
        assert by_window.max()<3e-6,by_window.max().item()
        for r,deviation in zip(match.to_dict("records"),by_window.tolist()):
            verifier.append(dict(file=r["file"],origin=r["origin"],role=role,stage0_final_difference=deviation))
        del archived,packed
        at.extend(new.tolist())
        bundles.append(stages)
    result={k:v[at] for k,v in bank.items()}
    compare_simple(result)
    result.update({f"stage{label}":torch.cat([x[label] for x in bundles]) for label in clean_labels})
    checked=index.iloc[at].reset_index(drop=True)
    return result,checked,pd.DataFrame(verifier),dict(issue_archive=origin,bind_receipt=digest(BINDING/"receipt.json"),
                                                       state_manifest=digest(NATIVE/"cache.json"),clean_labels=clean_labels)
