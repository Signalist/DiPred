"""Refit the same neural capacity from a strictly history-only anchor."""
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from data_band import MatchedWindows
from episode_model import UNIT, basis_context, coarse, support_issue
from fit_episode import FITS
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import ROOT, STEPS, fit, load, predict
from hidden_cache import tensor_keys
from medium_matching import matched_ids
from prepare_prefix_direction import BANK, common_observed, read_prefix
from regime_data import HISTORY
from response_reliability import ResponseInputs, local_response
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

MODES=("pair_aligned","pair_mse")


@torch.no_grad()
def strict_inputs(x,h,clock,proxy):
    past=coarse(common_observed(x,clock))
    present=coarse(h)
    lag=clock[:,None]*.02*torch.arange(1,21,device=x.device,dtype=x.dtype)[None]
    current=basis_context(past,present,lag)
    differences=torch.cat((present-past[:,:,-1:],present-past.mean(dim=2,keepdim=True)),dim=1)
    history,error=support_issue(x,clock,proxy)
    signed,predicted,base=local_response(error)
    return ResponseInputs(current,(differences/UNIT).asinh(),history,signed,predicted,base,h)


def prepare(p,ix,proxy):
    x,h=p.data["x"][ix],p.data["refs"][HISTORY][ix]
    rate=x.new_tensor(p.data["rows"].iloc[ix].rate.to_numpy())
    d=strict_inputs(x,h,rate,proxy)
    return d,d


def run():
    seed=42
    bank=MatchedWindows()
    fit_prior=FITS/"measured_prefix_42_480"
    folder=ROOT/"strict_zero_native"
    folder.mkdir(exist_ok=True,parents=True)
    definition=folder/"definition.json"
    registered=dict(code=sha_file(__file__),trainer=sha_file(ROOT/"fit_pair_state.py"),data=bank.provenance,
                    schedules=sha_file(fit_prior/"receipt.json"),anchor=HISTORY,arms=MODES,
                    history_proxy=sha_file(BANK/str(seed)/"receipt.json"))
    registered["arms"]=list(MODES)
    if not definition.exists():
        write(definition,registered)
    assert read_json(definition)==registered
    values,signed,proofs=[],[],{}
    for f in range(len(FOLDS)):
        a,_,evals,matched,*_=bank.fold(f)
        ids=matched_ids(matched,len(a.data["rows"]))["measured"]
        proxy=read_prefix(BANK/str(seed)/str(f)/"observed_prefix")
        source=prepare(a,ids,proxy)
        y=a.data["y"][ids]
        schedule=read_json(fit_prior/str(f)/"direct_moment"/"order.json")
        schedule=schedule+schedule
        seen=set(tensor_keys(a.data["x"][ids]))
        held=[]
        for p in evals:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            d=prepare(p,slice(None),proxy)
            held.append((p,d))
            records(values,p,f,"zero_history_anchor",0,seed,d[0].anchor.cpu())
        for name in MODES:
            path=folder/str(f)/name
            fit(path,source,y,a.data["rows"].iloc[ids],schedule,held,seed,name,sha_file(definition),False)
            proofs[f"{f}/{name}"]=sha_file(path/"receipt.json")
            for step in STEPS:
                model=load(path,step)
                for p,d in held:
                    delta,_=predict(model,d,name)
                    point=d[0].anchor.cpu()+delta
                    arm=f"zero_{name}"
                    records(values,p,f,arm,step,seed,point)
                    signed_rows(signed,p,arm,"strict_history",f,seed,step,point,delta)
            print("Matched refit with no native forecast in the input",f,name,flush=True)
    raw=with_columns(pd.DataFrame(values))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not raw.duplicated(key+["lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(signed).to_csv(folder/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(folder,"receipt.json",definition=sha_file(definition),fits=proofs,updates=len(proofs)*960,
                 predictor_inputs=["current_observed_window","strict_history_forecast","cadence","observed_proxy"],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
