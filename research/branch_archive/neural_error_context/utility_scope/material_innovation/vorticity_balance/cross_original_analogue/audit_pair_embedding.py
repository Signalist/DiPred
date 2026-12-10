"""Assess the learned neighborhood on held originals, with action energy fixed."""
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from analogue_geometry import (SHELLS, SITES, WIDTH, metric, power, rescale,
                               unique_history_pairs, view)
from data_band import MatchedWindows
from diagnose_analogues import aggregate_record
from fit_episode import strategy
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_state import load, observed_motion, predict
from fit_response_reliability import assemble
from hidden_cache import HiddenArchive, tensor_keys
from medium_matching import matched_ids
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
ARMS=("pair_aligned","pair_mse","pair_wrong","pair_history_query")


def local_codes(z):
    f=F.avg_pool3d(z.cuda(),(4,2,2)).permute(3,4,2,0,1).flatten(0,1)
    return F.normalize(f,dim=-1,eps=1e-6)


def blocks(z):
    s,n,_=z.shape
    return z.reshape(s,n,2,5,4,2,2).permute(0,3,1,2,4,5,6).flatten(3)


def inverse(z):
    s,_,n,_=z.shape
    return z.reshape(s,5,n,2,4,2,2).permute(0,2,3,1,4,5,6).reshape(s,n,-1)


def shells(bank,q):
    spread=lambda v,floor:v.std(1,keepdim=True,unbiased=False).clamp_min(floor)
    activity=metric(q.active,bank.active,spread(bank.active,.08))
    history=metric(q.past,bank.past,spread(bank.past,.12))+.25*activity
    keep=(q.rows.rate.to_numpy()[:,None]==bank.rows.rate.to_numpy()[None,:])
    keep&=(q.rows.group.to_numpy()[:,None]!=bank.rows.group.to_numpy()[None,:])
    keep&=(q.rows.file.to_numpy()[:,None]!=bank.rows.file.to_numpy()[None,:])
    _,nearest=unique_history_pairs(history.masked_fill(~torch.as_tensor(keep,device=history.device),torch.inf),bank.rows)
    return nearest[:,None].expand(-1,5,-1,-1)


def select(donor,q,source,selected,ranking):
    pool=selected.unflatten(-1,(SHELLS,WIDTH))
    order=ranking.gather(-1,selected).unflatten(-1,(SHELLS,WIDTH))
    ids=pool.gather(-1,order.argmin(dim=-1,keepdim=True)).squeeze(-1)
    i=torch.arange(SITES,device=ids.device)[:,None,None,None]
    j=torch.arange(5,device=ids.device)[None,:,None,None]
    signed=source[i,j,ids]
    table=signed.mean(dim=-2)
    target=blocks(q.error)
    cosine=(F.normalize(target,dim=-1)*F.normalize(table,dim=-1)).sum(-1).mean((0,1))
    coherence=(power(table)/power(signed).mean(-1).clamp_min(1e-9)).mean((0,1))
    return table,cosine,coherence


@torch.inference_mode()
def run():
    role="measured"
    bank,archive=MatchedWindows(),HiddenArchive()
    path=ROOT/"fits"/f"{role}_42"
    identity=read_json(path/"receipt.json")
    out=ROOT/"learned_retrieval"
    out.mkdir(exist_ok=True,parents=True)
    linear=pd.read_csv(ROOT/"diagnostic"/role/"source_scalars.csv")
    rows,terms,diagnostics=[],[],[]
    for fold in range(len(FOLDS)):
        a,_,targets,matches,_,cutoff,*_=bank.fold(fold)
        take=matched_ids(matches,len(a.data["rows"]))["measured"]
        point,proxy=strategy(role,fold,42,cutoff)
        e=view(a,take,point(a,take))
        fitted=assemble(a,take,archive,point,proxy)
        selected=set(tensor_keys(a.data["x"][take]))
        actual=blocks(e.error)
        anchor_strength=linear.query("fold==@fold and arm=='equal'").set_index("rate").scale.to_dict()
        models={}
        for arm in ARMS:
            part=path/str(fold)/arm
            assert sha_file(part/"receipt.json")==identity["fits"][f"{fold}/{arm}"]
            state=load(part,960)
            models[arm]=state,local_codes(predict(state,(fitted,fitted),arm)[1])
        for p in targets:
            assert selected.isdisjoint(tensor_keys(p.data["x"]))
            q=view(p,slice(None),point(p,slice(None)))
            u=assemble(p,slice(None),archive,point,proxy)
            nearest=shells(e,q)
            std=torch.cat((e.history,e.native),dim=1).std(1,keepdim=True,unbiased=False).clamp_min(.12)
            physical={k:metric(getattr(q,k),getattr(e,k),std)[:,None].expand(-1,5,-1,-1)
                      for k in ("native","history")}
            for mode,(net,src) in models.items():
                z=local_codes(predict(net,(u,u),mode)[1])
                physical[mode]=1-torch.einsum("stqc,stbc->stqb",z,src)
            matches={k:select(e,q,actual,nearest,v) for k,v in physical.items()}
            magnitude=power(matches["history"][0]).sqrt()
            exclude=torch.stack([power(v[0])>1e-15 for v in matches.values()]).all(0)
            alpha=q.error.new_tensor([anchor_strength[k] for k in q.rows.rate])[None,None,:]
            d={f"learned_{k}":inverse(rescale(v[0],magnitude*alpha*exclude)) for k,v in matches.items()}
            test=[power(blocks(v)) for v in d.values()]
            for v in test[1:]:
                torch.testing.assert_close(test[0],v,atol=2e-10,rtol=1e-5)
            for k,(_,cos,cohere) in matches.items():
                keys=q.rows[["file","group","boundary","rate"]].to_dict("records")
                diagnostics.extend(dict(**m,scope=p.scope,fold=fold,arm=k,cosine=a,coherence=b)
                                   for m,a,b in zip(keys,cos.tolist(),cohere.tolist()))
            records(rows,p,fold,"analogue_anchor",0,42,q.anchor.cpu())
            aggregate_record(p,q,role,fold,"measured",d,rows,terms)
        print("Held physical matching with learned, history and Native codes",fold,flush=True)
    x=with_columns(pd.DataFrame(rows))
    key=["scope","file","rate","boundary","arm","checkpoint","seed"]
    assert not x.duplicated(key+["lead"]).any() and x.groupby(key).lead.nunique().eq(20).all()
    x.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"signed_windows.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(diagnostics).to_csv(out/"directional_alignment.csv",index=False)
    save_receipt(out,"receipt.json",code=sha_file(__file__),fit=sha_file(path/"receipt.json"),
                 diagnostic=sha_file(ROOT/"diagnostic"/role/"receipt.json"),data=bank.provenance,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
