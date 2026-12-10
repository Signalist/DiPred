"""Train real future velocity residuals on the fixed nested measured direct readout."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file, write
from build_direct_oof import OUT as NESTED, data_source, fold_data
from fit_measured_scope import OUT as BASE, STEPS, with_columns
from fit_operator import predict, restore
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import SCALE
from run_innovations import read_json
from score_external import GZIP
from support_direction import ARMS, OddCorrection, prepare

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"odd_correction"
DIRECT_SEED = 42


def fit(folder, part, fixed, target, attr, order, seed, identity):
    folder.mkdir(parents=True, exist_ok=True)
    receipt = folder/"receipt.json"
    if receipt.exists():
        prev = read_json(receipt)
        assert prev["definition"]==identity and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in prev["products"].items())
        return
    example, query, values, _ = part
    torch.manual_seed(seed)
    net = OddCorrection().cuda()
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0005,weight_decay=.001)
    logs = []
    for j, ids in enumerate(order,1):
        x,q,e = example[ids],query[ids],values[attr][ids]
        delta,state = net(x,q,e)
        if j == 1:
            assert not delta.any()
            assert state.isfinite().all() and state.var()>0
        base = fixed[ids]
        err = ((base+delta-target[ids])/SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        err.mean().backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(),.8)
        key = net.keys[0].weight.grad.norm()
        value = net.value.weight.grad.norm()
        if j == 2:
            assert key>0 and value>0
        optimizer.step()
        if j in STEPS:
            torch.save(net.state_dict(),folder/f"step{j}.pt")
        row = torch.stack((err.mean(),err[:,:,0].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
                           delta.square().mean(),state.var(),grad,key,value)).detach().cpu().tolist()
        logs.append((j,*row))
    metrics = ["mse","first","early5","late5","increment_energy","state_variance","grad","key_grad","value_grad"]
    assert np.isfinite(logs).all()
    pd.DataFrame(logs,columns=["step",*metrics]).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(receipt,dict(definition=identity,updates=len(logs),parameters=sum(x.numel() for x in net.parameters()),
          products={p.name:sha_file(p) for p in folder.iterdir() if p!=receipt}))


def load_head(folder, step):
    key = f"step{step}.pt"
    weights = folder/key
    assert sha_file(weights)==read_json(folder/"receipt.json")["products"][key]
    model = OddCorrection().cuda().eval()
    model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
    return model


@torch.inference_mode()
def correction(net, part, arm):
    x,q,values,_ = part
    errors = values[arm]
    delta = []
    for a,b,c in zip(x.split(8),q.split(8),errors.split(8)):
        d,_ = net(a,b,c)
        delta.append(d.cpu())
    first = slice(0, len(delta[0]))
    expected = delta[0]
    negative,_ = net(x[first],q[first],-errors[first])
    zero,_ = net(x[first],q[first],torch.zeros_like(errors[first]))
    torch.testing.assert_close(negative.cpu(),-expected,atol=2e-7,rtol=2e-5)
    assert not zero.any()
    return torch.cat(delta)


def components(batch, fixed, delta, label, seed, fold, scope, step, split):
    residual = batch.target-fixed
    baseline = residual.square().mean(dim=(1,3,4))
    dot = (2*residual*delta).mean(dim=(1,3,4))
    energy = delta.square().mean(dim=(1,3,4))
    # Diagnostic only: use future labels to choose the sign of each entire lead.
    signs = dot.sign()
    upper = dot.abs()-energy
    actual = dot-energy
    torch.testing.assert_close(actual,baseline-(residual-delta).square().mean((1,3,4)),atol=6e-9,rtol=1e-4)
    raw = torch.stack((baseline,dot,energy,actual,upper,signs),dim=-1).tolist()
    return [dict(scope=scope, split=split, fold=fold, seed=seed, arm=label, checkpoint=step,
                 group=r["group"],file=r["file"],boundary=r["boundary"],rate=r["rate"],lead=t,
                 base_mse=a,twice_alignment=b,increment_energy=c,improvement=d,oracle_lead_sign_gain=e,lead_sign=s)
            for r,series in zip(batch.rows,raw) for t,(a,b,c,d,e,s) in enumerate(series,1)]


def run(seeds):
    panels, groups, evidence = data_source()
    nested = read_json(NESTED/"receipt.json")
    cache = CACHE/nested["pack"]
    assert sha_file(cache)==nested["pack_sha256"] and nested["no_stored_future_targets"]
    bank = torch.load(cache,map_location="cpu",weights_only=True)
    assert bank["definition"]==nested["definition"]
    direct = BASE/str(DIRECT_SEED)
    locked = read_json(direct/"receipt.json")
    for seed in seeds:
        out = OUT / str(seed)
        out.mkdir(parents=True,exist_ok=True)
        definition = out/"definition.json"
        identity = dict(code=sha_file(__file__),model=sha_file(ROOT/"support_direction.py"),
                        protocol=sha_file(ROOT/"DIRECTION_PROTOCOL.md"),archives=evidence,
                        seed=seed,direct_seed=DIRECT_SEED,steps=list(STEPS),modes=list(ARMS),
                        source_direct=sha_file(NESTED/"receipt.json"),deployed_direct=sha_file(direct/"receipt.json"))
        if not definition.exists():
            write(definition,identity)
        assert read_json(definition)==identity
        fits, scored, diagnosis, feature_checks = {}, [], [], []
        for fold,held in enumerate(groups):
            source,test,observed,ids,scope = fold_data(panels,held,fold)
            base = bank["folds"][fold]
            keys = ["file","group","boundary","rate"]
            assert base["source"]==source["rows"][keys].to_dict("records")
            assert base["outer"]==observed["rows"][keys].to_dict("records")
            direct_key = f"{fold}/expanded_blank"
            local = direct/direct_key
            assert sha_file(local/"receipt.json")==locked["fits"][direct_key]
            comparator = predict(restore(local,480),observed,list(range(len(ids))),"solve_blank")
            torch.testing.assert_close(comparator,base["outer_issue"])
            train_feature = prepare(source,base["source_issue"].cuda())
            score_feature = prepare(observed,base["outer_issue"].cuda())
            for feat,label in ((train_feature,"fit"),(score_feature,"outer")):
                feature_checks.append(dict(fold=fold,split=label,scope=scope,**feat[-1]))
            order = schedule(source,list(range(len(source["rows"]))),seed+fold)
            labels = inputs(test,ids)
            train_labels = inputs(source,list(range(len(source["rows"]))))
            fixed = base["outer_issue"]
            scored.extend(dict(r,scope=scope) for r in readouts(labels,fixed,"fixed_direct",0,seed,"direction",fold))
            for arm in ARMS:
                key = f"{fold}/{arm}"
                path = out/key
                fit(path,train_feature,base["source_issue"].cuda(),source["y"],arm,order,seed,sha_file(definition))
                fits[key] = sha_file(path/"receipt.json")
                for step in STEPS:
                    model = load_head(path,step)
                    delta = correction(model,score_feature,arm)
                    scored.extend(dict(r,scope=scope) for r in readouts(labels,fixed+delta,arm,step,seed,"direction",fold))
                    diagnosis.extend(components(labels,fixed,delta,arm,seed,fold,scope,step,"outer"))
                    if step==STEPS[-1]:
                        increment = correction(model,train_feature,arm)
                        diagnosis.extend(components(train_labels,base["source_issue"],increment,arm,
                                                    seed,fold,scope,step,"fit"))
                print(seed, fold, arm, "measured signed directional model",flush=True)
        frame = with_columns(pd.DataFrame(scored))
        keys = ["scope","file","group","boundary","rate","arm","checkpoint"]
        assert not frame.duplicated(keys+["lead"]).any() and frame.groupby(keys).lead.nunique().eq(20).all()
        products = {"physical_leads.csv.gz":frame,"components.csv.gz":pd.DataFrame(diagnosis),
                    "projection.csv":pd.DataFrame(feature_checks)}
        for key,table in products.items():
            table.to_csv(out/key,index=False,compression=GZIP if key.endswith(".gz") else None)
        write(out/"receipt.json",dict(definition=sha_file(definition),fits=fits,updates=len(fits)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(out/k) for k in products}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    run(p.parse_args().seeds)
