"""Refit the same factorized readout with a strictly history-only anchor and query."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from episode_model import build_inputs, coarse
from factor_state import state_input
from fit_episode import FITS
from fit_factor import fit,load_factor,predict
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import build_frozen,clocks
from hidden_cache import tensor_keys
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
MODE = "canonical_signed"
NAME = "strict_history_factor"


def make(p,ids,proxy):
    return history_input(*clocks(p,ids),p.data["refs"][HISTORY][ids],proxy)


@torch.no_grad()
def history_input(x,rate,h,proxy):
    """No Native array or weight is an argument of this prediction path."""
    n = len(x)
    last = x[:,:,-1:].expand_as(h)
    recent = x[:,:,-5:].mean(dim=2,keepdim=True).expand_as(h)
    older = x[:,:,:10].mean(dim=2,keepdim=True).expand_as(h)
    expected = torch.stack(tuple(coarse(v) for v in (last,recent,older,h)),dim=1)
    assert expected.shape==(n,4,2,20,8,16)
    return state_input(x,rate,build_inputs(x,rate,h,last,h,expected,proxy))


def run():
    torch.backends.cuda.matmul.allow_tf32=False
    bank=MatchedWindows()
    root=ROOT/"strict_history"
    root.mkdir(exist_ok=True)
    note=root/"definition.json"
    old=FITS/"measured_prefix_42_480"
    mixed=ROOT/"factor"/"measured_42"
    identity=dict(code=sha_file(__file__),architecture=sha_file(ROOT/"factor_state.py"),
                  matched_source=sha_file(old/"receipt.json"),matched_native=sha_file(mixed/"receipt.json"),
                  source=bank.provenance,strict_history_key=HISTORY,forecasts="past velocity and frozen X-only ensemble")
    if not note.exists():
        write(note,identity)
    assert read_json(note)==identity
    raw,proof=[],{}
    for f,_ in enumerate(FOLDS):
        a,_,targets,matches,_,cutoff,*_=bank.fold(f)
        take=matched_ids(matches,len(a.data["rows"]))["measured"]
        _,proxy=build_frozen(f,cutoff,42)
        p=make(a,take,proxy)
        bonds={v for v in tensor_keys(a.data["x"][take])}
        order=read_json(old/str(f)/"direct_moment"/"order.json")
        held=[]
        for t in targets:
            assert bonds.isdisjoint(tensor_keys(t.data["x"]))
            e=make(t,slice(None),proxy)
            held.append((t,e))
            records(raw,t,f,"strict_history_anchor",0,42,e.anchor.cpu())
        node=root/str(f)
        node.mkdir(exist_ok=True)
        fit(node,p,a.data["y"][take],order,held,MODE,42,sha_file(note))
        proof[str(f)]=sha_file(node/"receipt.json")
        for k in (240,480):
            model=load_factor(node,k)
            for t,v in held:
                point=v.anchor.cpu()+predict(model,v,MODE)[0]
                records(raw,t,f,NAME,k,42,point)
        print("complete history anchor and query",f,flush=True)
    table=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(root,"receipt.json",definition=sha_file(note),fits=proof,updates=len(proof)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    run()
