"""Replay frozen neural increments using the already issued physical trajectories."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE as REGISTERED_CACHE
from acquire import HERE as REGISTERED
from acquire import fingerprint, save, writes
from episode_data import Support
from fit_material import set_device
from history_basis import native_defaults
from kinematics_data import digest
from projected_phase import short_issues
from residual_neural import ARMS, HERE as NEURAL, STRONG, Corrector, context, frame_context
from state_data import CHECKPOINT

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("DIPRED_NEURAL_FROZEN_REPLAY_CACHE","/tmp/dipred-neural-replay-v1"))
SEEDS = (42,7,109)
PREVIOUS = ("native_material","history_standalone")
REFERENCES = ("native","simple_refit","simple_release","linear","strong_direct","strong_state_history",
              STRONG,"ordinary_logit","ordinary_ridge","fforma6","empirical","persistence","past_mean")
RESET = "same_weight_reset"


def read(path):
    return json.loads(path.read_text())


def require(path,sha):
    assert path.is_file() and digest(path)==sha,path
    return path


def source_paths():
    issue=read(REGISTERED/"issue.json")
    target=read(REGISTERED/"target.json")
    assert issue["issued_sha256"]==target["issued_sha256"]
    assert issue["native_calls"]==4*issue["windows"]==144 and issue["issued_with_observed_only"]
    return (REGISTERED_CACHE/issue["issued_path"],issue["issued_sha256"],
            REGISTERED_CACHE/target["target_path"],target["target_sha256"])


def weights():
    base=read(NEURAL/"lead_balance"/"receipt.json")
    repeat=read(NEURAL/"replication"/"receipt.json")
    assert tuple(repeat["seeds"])==SEEDS and not repeat["confirmation_opened"]
    assert repeat["baseline_seed42"]==digest(NEURAL/"lead_balance"/"balanced"/"physical_leads.csv.gz")
    result={}
    for s in SEEDS:
        if s==42:
            root=NEURAL/"lead_balance"/"balanced"
            check=base["weights"]["balanced"]
        else:
            root=NEURAL/"replication"/str(s)
            check={k:v["continued"] for k,v in repeat["repeated"][str(s)]["weights"].items()}
        result[str(s)]={}
        for arm in ARMS:
            path=require(root/f"{arm}_720.pt",check[arm]["weight"])
            result[str(s)][arm]=dict(path=str(path.relative_to(NEURAL)),sha256=digest(path))
    return result


def freeze():
    previous=read(REGISTERED/"freeze.json")
    source_issue, issued_hash, _, target_hash=source_paths()
    rec = dict(weights=weights(),model=digest(NEURAL/"residual_neural.py"),native_checkpoint=digest(CHECKPOINT),
               source_freeze=digest(REGISTERED/"freeze.json"),source_data=previous["source_data"],
               source_checkpoints=dict(replicate=digest(NEURAL/"replication"/"receipt.json"),
                                       balanced=digest(NEURAL/"lead_balance"/"receipt.json")),
               source_issue=str(source_issue.name),source_issue_sha256=issued_hash,source_target_sha256=target_hash,
               source_overlap_receipt=digest(REGISTERED/"content_audit.json"),reference=STRONG,seeds=list(SEEDS),
               protocol=digest(HERE/"PROTOCOL.md"),code=digest(Path(__file__)),data_read_for_freeze=0,
               originally_issued_native_denoises=144, independent_confirmation_opened=0)
    output=HERE/"freeze.json"
    if output.exists():
        assert read(output)==rec
    else:
        writes(output,rec)
    print("Frozen",len(rec["source_data"]),"registered original files and",sum(map(len,rec["weights"].values())),
          "verified model checkpoints.",flush=True)
    return rec


def cache_file():
    return CACHE/(digest(HERE/"freeze.json")[:20]+"-prediction.pt")


@torch.inference_mode()
def issue(config):
    set_device()
    native_defaults()
    src, tag, _, _=source_paths()
    archived=torch.load(require(src,tag),map_location="cpu",weights_only=False)
    fields=archived["prediction"]
    tags=archived["rows"]
    x=archived["x"].cuda()
    assert tuple(x.shape)==(36,2,20,32,64) and len(tags)==36
    assert len({v["file"] for v in tags})==9 and all(v["steps"]==[99,66,33,0] for v in tags)
    assert all(fingerprint(a)==t["x_sha256"] and fingerprint(b)==t["native_sha256"]
               for a,b,t in zip(archived["x"],fields["native"],tags))
    support=Support()
    bank=dict(x=x,support=short_issues(x,support),**{k:fields[k].cuda() for k in REFERENCES})
    common=context(bank)
    feature={k:frame_context(bank,k,common) for k in ARMS}
    poison=dict(bank,native=torch.full_like(bank["native"],float("nan")))
    maybe=frame_context(poison,"history_recurrent",context(poison))
    assert all(torch.equal(a,b) for a,b in zip(maybe,feature["history_recurrent"]))
    assert not any(k in bank for k in ("target","future","y"))
    new={}
    first_discrepancy={}
    center=bank[STRONG]
    for seed in SEEDS:
        for arm,record in config["weights"][str(seed)].items():
            path=require(NEURAL/record["path"],record["sha256"])
            model=Corrector().cuda().eval()
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            d,_=model(*feature[arm],arm)
            new[f"{arm}__{seed}"]=(center+d).cpu()
            if arm=="native_recurrent":
                reset,_=model(*feature[arm],"native_parallel")
                value=float((reset[:,:,0]-d[:,:,0]).abs().max())
                assert value<1e-6
                first_discrepancy[str(seed)]=value
                new[f"{RESET}__{seed}"]=(center+reset).cpu()
    assert all(t.shape==x.shape and t.isfinite().all() for t in new.values())
    save(dict(rows=tags,prediction=new),cache_file())
    pd.DataFrame(tags).to_csv(HERE/"observation_ledger.csv",index=False)
    writes(HERE/"issue.json",dict(freeze=digest(HERE/"freeze.json"),source_issue_sha256=tag,
                                 cache_path=cache_file().name,cache_sha256=digest(cache_file()),
                                 archive_originally_issued_native_calls=144,replay_new_native_calls=0,
                                 observation_ledger_sha256=digest(HERE/"observation_ledger.csv"),
                                 target_opened_for_issue=False,forecast_sets=len(new),windows=len(tags),
                                 history_native_poison_invariance=True,
                                 first_frame_reset_max_physical_difference=first_discrepancy))
    print("Issued",len(new),"frozen forecast sets on",len(tags),"cached physical windows.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("freeze","issue"))
    a=p.parse_args()
    config=freeze()
    if a.action=="issue":
        issue(config)
