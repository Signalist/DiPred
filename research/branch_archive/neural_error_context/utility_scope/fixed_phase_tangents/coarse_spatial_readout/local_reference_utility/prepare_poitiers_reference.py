"""Issue the old Poitiers direct anchor in its original dependency environment."""

import hashlib
import json
import os
from pathlib import Path

import torch

from episode_data import Support as ReleaseSupport
from fit_measured_scope import OUT as ACTIVE
from fit_operator import predict, restore
from issue_history_response import PureHistory
from issue_source_anchors import reference_batch
from local_context_operator import observed_features as release_features, query_features
from poitiers_panel import VELOCITY_RATIO
from train_prefix import configure


HERE=Path(__file__).resolve().parent
ACTIVE_SOURCE=HERE.parent.parent.parent/"material_innovation"/"vorticity_balance"
ARCHIVE=ACTIVE_SOURCE/"independent_cylinder"
SEEDS=(42,7,109)
FOLD=3


def read(p):
    return json.loads(p.read_text())


def filestamp(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(2**20),b""):
            h.update(block)
    return h.hexdigest()


@torch.no_grad()
def issued_anchor(raw):
    """Rebuild the published expanded-blank reference without its solver or future labels."""
    s=raw["x"].cuda().contiguous()
    h=torch.stack([raw["predictions"][str(j)]["strict_full"] for j in SEEDS]).mean(0)
    b=raw["shared"]["native"]
    u=raw["shared"]["strong_state_history"]
    n,k,r=(x.cuda()*VELOCITY_RATIO for x in (b,h,u))
    engine=PureHistory(0)
    assert engine.path.native is None and engine.path.center.issue.native is None
    views=torch.cat([reference_batch(x,2,v,w,z,[engine])[0]
                     for x,v,w,z in zip(*(q.split(2) for q in (s,n,k,r)))])
    base=views[:,0].cuda()
    helper=ReleaseSupport()
    examples,errors=(torch.cat(t) for t in zip(*(release_features(x,helper) for x in s.split(8))))
    rates=s.new_full((len(s),),2)
    q,d=query_features(s,base,k,n,rates)
    train=ACTIVE/"42"
    cert=read(train/"receipt.json")
    case=f"{FOLD}/expanded_blank"
    path=train/case
    assert filestamp(path/"receipt.json")==cert["fits"][case]
    model=restore(path,480)
    strong=predict(model,dict(c=base,features=(examples,errors,q,d)),list(range(len(s))),"solve_blank")
    return s.cpu(),n.cpu(),k.cpu(),strong.cpu(),filestamp(path/"receipt.json"),base.cpu()



def run():
    configure()
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_num_threads(4)
    bundle=ARCHIVE/"issue.json"
    proof=read(bundle)
    tag=filestamp(ARCHIVE/"registration.json")[:20]
    cache=Path(os.environ.get("DIPRED_INDEPENDENT_CYLINDER_CACHE","/tmp/dipred-independent-cylinder-v1"))
    origin=cache/f"{tag}-issued.pt"
    assert filestamp(origin)==proof["issued_tensor"] and not proof["labels_read"]
    raw=torch.load(origin,map_location="cpu",weights_only=False)
    assert "y" not in raw
    x,b,h,anchor,stamp,measured=issued_anchor(raw)
    folder=HERE/"poitiers_reference"
    folder.mkdir(exist_ok=True)
    dest=cache/f"local-strong-anchor-{tag}.pt"
    torch.save(dict(observed=x,native=b,history=h,anchor=anchor,measured_only=measured,
                    velocity_ratio=float(VELOCITY_RATIO)),dest)
    record=dict(cache=dest.name,sha256=filestamp(dest),original_issue=filestamp(bundle),
                frozen_model=stamp,windows=len(x),new_native_denoises=0,future_values_read=0,
                new_confirmation_opened=0,code=filestamp(Path(__file__)))
    (folder/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    print(record,flush=True)


if __name__=="__main__":
    run()
