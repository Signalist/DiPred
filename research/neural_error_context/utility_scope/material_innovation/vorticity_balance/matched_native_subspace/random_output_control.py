"""Determine whether a rank-matched but arbitrary decoder partition suffices."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from fit_episode import FITS,strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_output_coordinates import ROOT,Case,STEPS,fit,load,predict
from fit_response_reliability import assemble
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from observation_space import DIM,RANK,SITES
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure


def fixed_partition(fold):
    generator=torch.Generator().manual_seed(8013+fold)
    planes=torch.randn((SITES,DIM,RANK),dtype=torch.float64,generator=generator)
    if fold not in range(len(FOLDS)):
        raise ValueError("Unknown outer fold.")
    q=torch.linalg.qr(planes).Q
    torch.testing.assert_close(q.mT@q,torch.eye(RANK,dtype=q.dtype).expand(SITES,-1,-1),
                               atol=1e-12,rtol=1e-12)
    return q.cuda()


def add(p,ix,b,h,g,q):
    z=assemble(p,ix,b,h,g)
    matrices=q.unsqueeze(0).expand(len(z),-1,-1,-1)
    return Case(z,matrices,matrices)


def run():
    bank,archive=MatchedWindows(),HiddenArchive()
    registered=ROOT/"structured"/"measured_42"
    old=FITS/"measured_prefix_42_480"
    out=ROOT/"randomized"
    out.mkdir(exist_ok=True)
    identity=out/"definition.json"
    proof=dict(code=sha_file(__file__),prior_structure=sha_file(registered/"receipt.json"),
               schedule=sha_file(old/"receipt.json"),archive=sha_file(RECORD/"receipt.json"),
               data=bank.provenance)
    if not identity.exists():
        write(identity,proof)
    assert read_json(identity)==proof
    scores,utility,refs=[],[],{}
    for f in range(len(FOLDS)):
        a,_,targets,pairs,_,cut,*_=bank.fold(f)
        ix=matched_ids(pairs,len(a.data["rows"]))["measured"]
        anchor,proxy=strategy("measured",f,42,cut)
        q=fixed_partition(f)
        source=add(a,ix,archive,anchor,proxy,q)
        y=a.data["y"][ix]
        schedule=read_json(old/str(f)/"direct_moment"/"order.json")
        schedule=schedule+schedule
        masks={k for k in tensor_keys(a.data["x"][ix])}
        held=[]
        for p in targets:
            assert masks.isdisjoint(tensor_keys(p.data["x"]))
            data=add(p,slice(None),archive,anchor,proxy,q)
            held.append((p,data))
            records(scores,p,f,"input_anchor",0,42,data.anchor.cpu())
        folder=out/str(f)
        fit(folder,source,y,held,schedule,"structured",42,sha_file(identity),False)
        refs[str(f)]=sha_file(folder/"receipt.json")
        for step in STEPS:
            mode=load(folder,step)
            for p,data in held:
                d=predict(mode,data,"structured")
                estimate=data.anchor.cpu()+d
                records(scores,p,f,"randomized",step,42,estimate)
                signed_rows(utility,p,"randomized","measured",f,42,step,estimate,d)
        print("Arbitrary rank-three output partition, matched full-field budget",f,flush=True)
    df=with_columns(pd.DataFrame(scores))
    key=["scope","file","boundary","rate","arm","seed","checkpoint"]
    assert not df.duplicated(key+["lead"]).any() and df.groupby(key).lead.nunique().eq(20).all()
    df.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(identity),fits=refs,updates=len(refs)*960,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
