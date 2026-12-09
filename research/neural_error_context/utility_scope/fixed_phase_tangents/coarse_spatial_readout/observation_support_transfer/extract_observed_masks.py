"""Produce a target-free mask cache from the registered PIV past only."""

import json
import os
from pathlib import Path

import torch

from poitiers_panel import VELOCITY_RATIO, velocity


HERE=Path(__file__).resolve().parent
ARCHIVE=HERE.parents[2]/"material_innovation"/"vorticity_balance"/"independent_cylinder"
LOCAL=Path(os.environ.get("DIPRED_INDEPENDENT_CYLINDER_CACHE","/tmp/dipred-independent-cylinder-v1"))
OUT=HERE/"observed_masks"


def digest(p):
    import hashlib
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


def read(p):
    return json.loads(p.read_text())


def main():
    torch.set_num_threads(4)
    registration=ARCHIVE/"registration.json"
    proof=read(ARCHIVE/"issue.json")
    register=read(registration)
    tag=digest(registration)[:20]
    past=LOCAL/f"{tag}-issued.pt"
    assert digest(past)==proof["issued_tensor"] and proof["labels_read"]==0
    record=torch.load(past,map_location="cpu",weights_only=False)
    assert "y" not in record
    masks=[]
    for row,x in zip(record["rows"],record["x"]):
        filename=register["archive_identity"][row["case"]]["name"]
        observed,valid=velocity(LOCAL/filename,row,"observed")
        torch.testing.assert_close(observed*VELOCITY_RATIO,x,atol=0,rtol=0)
        masks.append(valid)
    masks=torch.stack(masks)
    assert masks.dtype==torch.bool and masks.shape==(35,20,32,64)
    destination=LOCAL/f"observation-support-past-{tag}.pt"
    torch.save({"valid":masks},destination)
    OUT.mkdir(exist_ok=True)
    note=dict(source_code=digest(Path(__file__)),input_issue=digest(ARCHIVE/"issue.json"),
              registration=digest(registration),past_fingerprint=digest(past),mask_file=destination.name,
              masks_sha256=digest(destination),past_windows=len(masks),future_values_read=0,
              new_native_denoises=0,new_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(note,indent=2,sort_keys=True)+"\n")
    print("Past masks exactly matched all",len(masks),"sealed forecast inputs",flush=True)


if __name__=="__main__":
    main()
