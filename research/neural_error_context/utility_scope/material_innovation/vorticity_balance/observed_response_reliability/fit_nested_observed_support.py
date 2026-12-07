"""Measure whether short-proxy improvement improves genuine 20-frame correction."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from check_nested_observed_support import ROOT, build
from data_band import MatchedWindows
from fit_episode import FITS, strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_response_reliability import STEPS, assemble, predict, restore, train
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from test_full_observed_support import ARMS, change_error, fit_proxy
from train_prefix import configure


def run():
    bank,archive = MatchedWindows(),HiddenArchive()
    prox = ROOT/"nested_observations"
    proof = read_json(prox/"receipt.json")
    source = FITS/"measured_prefix_42_480"
    out = ROOT/"nested_correction"
    out.mkdir(exist_ok=True)
    recipe = out/"definition.json"
    ident = dict(code=sha_file(__file__),proxy=sha_file(prox/"receipt.json"),source=bank.provenance,
                 native=sha_file(RECORD/"receipt.json"),upstream=sha_file(source/"receipt.json"),
                 trainer=sha_file(ROOT/"fit_response_reliability.py"),arms=list(ARMS))
    if not recipe.exists():
        write(recipe,ident)
    assert read_json(recipe)==ident
    scores, terms, digest = [],[],{}
    for fold in range(len(FOLDS)):
        p, _, targets, match, _, cutoff, *_ = bank.fold(fold)
        ids = matched_ids(match,len(p.data["rows"]))["measured"]
        x = build(p,ids)
        anchor, original_proxy = strategy("measured",fold,42,cutoff)
        a = assemble(p,ids,archive,anchor,original_proxy)
        y = p.data["y"][ids]
        ids_from_fit = set(tensor_keys(p.data["x"][ids]))
        order = read_json(source/str(fold)/"direct_moment"/"order.json")
        held = []
        for trial in targets:
            assert ids_from_fit.isdisjoint(tensor_keys(trial.data["x"]))
            h = assemble(trial,slice(None),archive,anchor,original_proxy)
            material = build(trial,slice(None))
            records(scores,trial,fold,"response_anchor",0,42,h.anchor.cpu())
            held.append((trial,h,material))
        for mode in ARMS:
            tag = f"{fold}/{mode}"
            node = prox/tag
            assert sha_file(node/"receipt.json") == proof["fits"][tag]
            proxy = fit_proxy(node,x,mode,order,proof["definition"],False)
            a0,_ = change_error(a,x,proxy,mode)
            validation = [(p,change_error(h,m,proxy,mode)[0]) for p,h,m in held]
            path = out/tag
            train(path,a0,y,order,validation,"response_parallel",42,sha_file(recipe),False)
            digest[tag] = sha_file(path/"receipt.json")
            for step in STEPS:
                net = restore(path,step)
                for p,h in validation:
                    d = predict(net,h,"response_parallel")[0]
                    v = h.anchor.cpu()+d
                    records(scores,p,fold,mode,step,42,v)
                    signed_rows(terms,p,mode,"measured",fold,42,step,v,d)
            print("Nested full-window correction transfer",fold,mode,flush=True)
    data = with_columns(pd.DataFrame(scores))
    key = ["scope","file","boundary","rate","arm","checkpoint","seed"]
    assert not data.duplicated(key+["lead"]).any() and data.groupby(key).lead.nunique().eq(20).all()
    data.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(recipe),fits=digest,updates=len(digest)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
