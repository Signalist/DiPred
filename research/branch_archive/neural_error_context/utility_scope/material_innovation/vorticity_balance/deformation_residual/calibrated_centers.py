"""Rejoin existing strongest motion predictions to precisely the registered raw fields."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from deformation_data import CACHE,ROOT,TRANSFER,load
from prepare_coverage import key
from run_innovations import read_json

MOTION=ROOT.parent/"correction_confidence"
STATE=ROOT.parent/"residual_state"
STATE_CACHE=Path("/tmp/dipred-cylinder-state-v1")
MOTION_CACHE=Path("/tmp/dipred-correction-confidence")
ROLES={"sim_fit":"fit","sim_validation":"source_held"}
SEEDS=(42,7,109)


def manifest():
    paths=(MOTION/"archive_receipt.json",MOTION/"transfer_freeze.json",MOTION/"results/receipt.json",STATE/"data_receipt.json",ROOT/"data.json")
    return {a.name if a.name!="data_receipt.json" else "state_data_receipt":sha_file(a) for a in paths}


def calibrated_panels():
    original=load()
    path=CACHE/"deformation_calibrated_fields.pt"
    stamp=ROOT/"calibrated_centers.json"
    proof=manifest()
    if path.exists() and stamp.exists():
        note=read_json(stamp)
        assert note["identity"]==proof and note["cache"]==sha_file(path)
        values=torch.load(path,map_location="cpu",weights_only=False)
    else:
        values={}
        data_receipt=read_json(STATE/"data_receipt.json")
        motion_receipt=read_json(MOTION/"archive_receipt.json")
        launch=read_json(MOTION/"transfer_freeze.json")
        for name,role in ROLES.items():
            a=STATE_CACHE/f"{role}.pt"
            b=MOTION_CACHE/f"{role}.pt"
            assert sha_file(a)==data_receipt["roles"][role]["cache"] and sha_file(b)==motion_receipt["caches"][role]["sha256"]
            raw=torch.load(a,map_location="cpu",weights_only=False)
            motion=torch.load(b,map_location="cpu",weights_only=False)
            lookup={key(row):j for j,row in enumerate(raw["rows"])}
            ids=[lookup[key(row)] for row in original[name]["rows"]]
            assert torch.equal(raw["fields"]["x"][ids],original[name]["x"]) and torch.equal(raw["fields"]["y"][ids],original[name]["y"])
            middle=raw["fields"]["spatial_midpoint"][ids]
            rates=[r["rate"] for r in original[name]["rows"]]
            data=[]
            for seed in SEEDS:
                delta=motion[f"support_{seed}"][ids]
                clock=torch.tensor([launch["candidates"][str(seed)]["fit_clock"][str(rate)] for rate in rates])
                data.append((middle+delta)+(clock[:,None,:,None,None]-1)*delta)
            values[name]=torch.stack(data)
        values["new_forcing"]=original["new_forcing"]["additional_reference"]
        # Confirm that source-held metrics reproduce the previously published motion release.
        prev=pd.read_csv(MOTION/"results/physical_leads.csv.gz")
        prev=prev.query("panel=='source_held' & arm=='fit_clock' & checkpoint==480 & seed==42")
        view=original["sim_validation"]
        m=(values["sim_validation"][0]-view["y"]).square().mean((1,3,4))
        ids=["domain","file","origin","rate","member"]
        table=pd.DataFrame(view["rows"])[ids]
        now=pd.concat([table,pd.DataFrame(m.numpy(),columns=range(1,21))],axis=1).melt(id_vars=ids,var_name="lead",value_name="actual")
        z=now.merge(prev[[*ids,"lead","mse"]],on=[*ids,"lead"],validate="one_to_one")
        assert len(z)==len(now)==len(prev) and (z.actual-z.mse).abs().max()<7e-7,(len(z),len(prev))
        candidate=path.with_suffix(".part")
        torch.save(values,candidate)
        candidate.replace(path)
        write(stamp,dict(identity=proof,cache=sha_file(path),held_max_mse_drift=float((z.actual-z.mse).abs().max()),
                         added_native_denoises=0))
    for name,data in original.items():
        data["calibrated"]=values[name]
    return original
