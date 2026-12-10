"""Train recurrent transfer of observed error relations on grouped held-out PIV."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as DIRECT,data_source,fold_data
from covariance_transfer import MODES,TransferState
from cross_covariance import prepare
from fit_coupling import OUT as PREVIOUS,decompose
from fit_measured_scope import STEPS,with_columns
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"covariance_transfer"
SEED = 42


def design(part,past,mode):
    observed,errors,query,cross,_ = past
    rate = torch.as_tensor(part["rows"].rate.to_numpy(),device=query.device)
    return observed,errors,query,cross[MODES[mode]],rate


def fit(folder,feature,base,truth,mode,order,stamp):
    folder.mkdir(parents=True,exist_ok=True)
    proof = folder/"receipt.json"
    if proof.exists():
        known = read_json(proof)
        assert known["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in known["products"].items())
        return
    torch.manual_seed(SEED)
    net = TransferState().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    run = []
    recur = mode.startswith("recurrent")
    for j,items in enumerate(order,1):
        delta,state = net(*(z[items] for z in feature),recur)
        error = ((base[items]+delta-truth[items])/SCALE).square()
        if j==1:
            assert not delta.any()
        opt.zero_grad(set_to_none=True)
        error.mean().backward()
        g = nn.utils.clip_grad_norm_(net.parameters(),.7)
        relation = net.relation.weight.grad.norm()
        initial = net.initial[0].weight.grad.norm()
        if j==2:
            assert relation>0 and initial>0 and delta.mean(dim=2).abs().amax()<2e-8
        opt.step()
        trace = torch.stack((error.mean(),error[:,:,0].mean(),error[:,:,:5].mean(),error[:,:,-5:].mean(),
                             delta.square().mean(),state.var(),g,relation,initial)).detach().cpu().tolist()
        run.append((j,*trace))
        if j in STEPS:
            torch.save(net.state_dict(),folder/f"step{j}.pt")
    assert np.isfinite(run).all()
    columns = ["step","mse","first","early5","late5","increment_energy","state_var","grad","relation_grad","init_grad"]
    pd.DataFrame(run,columns=columns).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(proof,dict(definition=stamp,parameters=sum(v.numel() for v in net.parameters()),
          updates=len(run),products={p.name:sha_file(p) for p in folder.iterdir() if p!=proof}))


def restore(folder,step):
    path = folder/f"step{step}.pt"
    assert sha_file(path)==read_json(folder/"receipt.json")["products"][path.name]
    model = TransferState().cuda().eval()
    model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def predict(net,feature,recur,audit=False):
    result,stats = [],[]
    for batch in zip(*(z.split(8) for z in feature)):
        delta,state = net(*batch,recur)
        assert delta.mean(dim=2).abs().amax()<2e-8
        result.append(delta.cpu())
        if audit:
            _,cleared = net(*batch,recur,reset=True)
            pairs = torch.stack((state.square().mean(dim=(1,3,4)).sqrt(),
                                 (state-cleared).square().mean(dim=(1,3,4)).sqrt()),dim=-1)
            stats.extend(pairs.cpu().tolist())
    return torch.cat(result),stats


def run():
    dataset,groups,hashes = data_source()
    proof = DIRECT/"receipt.json"
    inputs_direct = read_json(proof)
    pack = CACHE/inputs_direct["pack"]
    assert inputs_direct["no_stored_future_targets"] and sha_file(pack)==inputs_direct["pack_sha256"]
    frozen = torch.load(pack,map_location="cpu",weights_only=True)
    OUT.mkdir(exist_ok=True)
    lock = OUT/"definition.json"
    stamp = dict(code=sha_file(__file__),model=sha_file(ROOT/"covariance_transfer.py"),
                 protocol=sha_file(ROOT/"TRANSFER_PROTOCOL.md"),direct=sha_file(proof),data=hashes,
                 short_diagnostic=sha_file(ROOT/"prequential_covariance"/"receipt.json"),
                 features=sha_file(ROOT/"cross_covariance.py"),seed=SEED,steps=list(STEPS),modes=MODES)
    if not lock.exists():
        write(lock,stamp)
    assert read_json(lock)==stamp
    rows,analysis,initial,lineage = [],[],[],{}
    for f,h in enumerate(groups):
        p,panel,test,ids,scope = fold_data(dataset,h,f)
        old = frozen["folds"][f]
        lookup = ["file","group","boundary","rate"]
        assert old["source"]==p["rows"][lookup].to_dict("records")
        assert old["outer"]==test["rows"][lookup].to_dict("records") and old["scope"]==scope
        assert set(p["rows"].group).isdisjoint(test["rows"].group)
        a,z = old["source_issue"],old["outer_issue"]
        train = prepare(p,a.cuda())
        legal = prepare(test,z.cuda())
        order = schedule(p,list(range(len(a))),SEED+f)
        truth = inputs(panel,ids)
        original_truth = inputs(p,list(range(len(a))))
        rows.extend(dict(r,scope=scope) for r in readouts(truth,z,"fixed_direct",0,SEED,"measured",f))
        for mode in MODES:
            name = f"{f}/{mode}"
            folder = OUT/name
            features = design(p,train,mode)
            eval_features = design(test,legal,mode)
            fit(folder,features,a.cuda(),p["y"],mode,order,sha_file(lock))
            lineage[name] = sha_file(folder/"receipt.json")
            for step in STEPS:
                model = restore(folder,step)
                delta,states = predict(model,eval_features,mode.startswith("recurrent"),audit=step==STEPS[-1])
                rows.extend(dict(r,scope=scope) for r in readouts(truth,z+delta,mode,step,SEED,"measured",f))
                analysis.extend(decompose(truth,z,delta,mode,f,SEED,scope,step,"outer"))
                if step==STEPS[-1]:
                    for r,seq in zip(truth.rows,states):
                        initial.extend(dict(scope=scope,fold=f,mode=mode,file=r["file"],boundary=r["boundary"],
                                            rate=r["rate"],lead=i,state_rms=a,reset_delta_rms=b)
                                       for i,(a,b) in enumerate(seq,1))
                    d,_ = predict(model,features,mode.startswith("recurrent"))
                    analysis.extend(decompose(original_truth,a,d,mode,f,SEED,scope,step,"fit"))
            print(f,mode,"directional transfer complete",flush=True)
    q = with_columns(pd.DataFrame(rows))
    keys = ["scope","file","boundary","rate","arm","checkpoint"]
    assert not q.duplicated(keys+["lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    previous = checked(PREVIOUS/"42","physical_leads.csv.gz")
    previous = previous[previous.arm.isin(("graph_signed","graph_motion","node_motion"))]
    pairs = [(a,"fixed_direct") for a in MODES]
    pairs += [("recurrent_oriented",a) for a in (*MODES,"graph_signed","graph_motion","node_motion")
              if a!="recurrent_oriented"]
    table = fit_scores(pd.concat((q,previous),ignore_index=True),pairs,STEPS)
    products = {"physical_leads.csv.gz":q,"paired.csv":table,"alignment.csv.gz":pd.DataFrame(analysis),
                "initial_state.csv.gz":pd.DataFrame(initial)}
    for name,w in products.items():
        w.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(lock),fits=lineage,updates=len(lineage)*STEPS[-1],
          new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(OUT/k) for k in products}))
    print(table.query("view=='full'&checkpoint==480&rate==0&metric=='mse'")[
          ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
