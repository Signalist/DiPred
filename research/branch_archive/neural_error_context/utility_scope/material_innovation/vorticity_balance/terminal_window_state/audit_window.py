"""Separate original identity, physical clock and observation window at frozen weights."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_bands import pair_terms
from data_band import MatchedWindows
from fit_hidden import load,prediction,read_fields
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from initial_inputs import KEYS
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from terminal_inputs import SWAPS,order,packets,substitute,terminal

ROOT=Path(__file__).resolve().parent
PREVIOUS=ROOT.parent/"native_hidden_crosslead"
NAMES=("current",*SWAPS)
CASES=(
    ("measured","terminal",42,"measured_stage_controls","terminal_hidden"),
    ("mixed","terminal",42,"stage_controls","terminal_hidden"),
    *(( "measured","all",s,f"fits/measured_{s}","hidden_aligned") for s in (42,7,109)),
    ("mixed","all",42,"fits/mixed_42","hidden_aligned"),
)


def scale(path,fold):
    release=PREVIOUS/f"fits/{path}"
    file=release/f"{fold}/scales.pt"
    assert sha_file(file)==read_json(release/"receipt.json")["scales"][str(fold)]
    return tuple(tuple(t.cuda() for t in pair) for pair in torch.load(file,map_location="cpu",weights_only=True))


@torch.inference_mode()
def populate(p,f,seed,role,view,q,z,net,raw,signed,parity):
    y=p.data["y"].cpu()
    base=p.base().cpu()
    e=y-base
    metadata=p.data["rows"][KEYS].reset_index(drop=True)
    x_sha=tensor_keys(p.data["x"])
    for mode in NAMES:
        if mode=="current":
            used=z
        else:
            donors=order(metadata,mode,seed+f*51)
            if (donors<0).any():
                raise ValueError(f"Unpaired cells in evaluated panel {p.scope}, {mode}")
            assert all(x_sha[i]!=x_sha[j] for i,j in enumerate(donors))
            used,err=substitute(z,donors)
            for i,j in enumerate(donors):
                src=metadata.iloc[i]
                alt=metadata.iloc[j]
                parity.append(dict(fold=f,scope=p.scope,role=role,view=view,seed=seed,
                                   arm=mode,**src.to_dict(),donor_file=alt.file,donor_group=int(alt.group),
                                   donor_boundary=int(alt.boundary),donor_rate=int(alt.rate),
                                   hidden_change_norm=float((used[i]-z[i]).square().mean().sqrt()),max_norm_error=err))
        delta,_,state=prediction(net,(q,used),"terminal_hidden")
        assert not delta[:,:,0].any()
        start=len(raw)
        records(raw,p,f,mode,960,seed,base+delta)
        for row in raw[start:]:
            row.update(role=role,representation=view)
        for region in ("whole","demeaned","last5"):
            u,v=e,delta
            if region=="last5":
                u,v=u[:,:,-5:],v[:,:,-5:]
            if region=="demeaned":
                u,v=(x-x.mean(2,keepdim=True) for x in (u,v))
            risk=pair_terms(u,v).tolist()
            signed.extend(dict(scope=p.scope,fold=f,seed=seed,role=role,representation=view,arm=mode,
                               region=region,**k,baseline_mse=a,twice_alignment=b,energy=c,mse=d)
                          for k,(a,b,c,d) in zip(metadata.to_dict("records"),risk))


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    data=MatchedWindows()
    archive=HiddenArchive()
    raw,signed,parity=[],[],[]
    hashes={}
    for f,_ in enumerate(FOLDS):
        _,_,panels,*_=data.fold(f)
        for role,view,seed,directory,arm in CASES:
            root=PREVIOUS/directory
            key=f"{f}/{arm}"
            path=root/key
            assert sha_file(path/"receipt.json")==read_json(root/"receipt.json")["fits"][key]
            label=f"{role}/{view}/{seed}/{f}"
            hashes[label]=sha_file(path/"step960.pt")
            net=load(path,960)
            scales=scale(f"{role}_{seed}",f)
            for p in panels:
                query,z=packets(read_fields(p,archive),scales)
                if view=="terminal":
                    z=terminal(z)
                populate(p,f,seed,role,view,query,z,net,raw,signed,parity)
            print("frozen window identity audit",label,flush=True)
    out=ROOT/"frozen"
    out.mkdir(exist_ok=True)
    tr=with_columns(pd.DataFrame(raw))
    keys=["scope","fold","file","rate","boundary","seed","role","representation","arm"]
    assert not tr.duplicated(keys+["lead"]).any() and tr.groupby(keys).lead.nunique().eq(20).all()
    tr.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(parity).to_csv(out/"frozen_donors.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
                 projection=sha_file(RECORD/"receipt.json"),source=data.provenance,weights=hashes,
                 training_updates=0,native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
