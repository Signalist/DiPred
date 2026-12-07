"""Train and audit conditional temporal coupling after the frozen measured corrector."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire import CACHE
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as DIRECT,data_source,fold_data
from coupled_state import CoupledState,MODES,inputs as features
from fit_measured_scope import OUT as BASE,STEPS,with_columns
from fit_signed_state import inputs,readouts,schedule
from local_context_operator import SCALE
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"fit"
BASE_SEED = 42


def train(path,x,fixed,truth,order,mode,seed,definition):
    path.mkdir(parents=True,exist_ok=True)
    receipt = path/"receipt.json"
    if receipt.exists():
        old = read_json(receipt)
        assert old["definition"]==definition and read_json(path/"order.json")==order
        assert all(sha_file(path/k)==v for k,v in old["products"].items())
        return
    torch.manual_seed(seed)
    net = CoupledState().cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0004,weight_decay=.001)
    trace = []
    for step,idx in enumerate(order,1):
        change,z,c,defect = net(*(v[idx] for v in x),mode,inspect=step<=2)
        y = fixed[idx]+change
        if step <= 2:
            assert change.mean(dim=2).abs().amax()<2e-8 and defect<2e-5
        if step == 1:
            assert torch.equal(y,fixed[idx])
        err = ((truth[idx]-y)/SCALE).square()
        opt.zero_grad(set_to_none=True)
        err.mean().backward()
        before = nn.utils.clip_grad_norm_(net.parameters(),.8)
        support = net.support[0].weight.grad.norm()
        state = net.coupling.weight.grad.norm()
        if step == 2:
            assert support>0 and state>0
        opt.step()
        terms = (err.mean(),err[:,:,0].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
                 change.square().mean(),z.var(),c.mean(),c.var(),before,support,state)
        trace.append((step,*torch.stack(terms).detach().cpu().tolist()))
        if step in STEPS:
            torch.save(net.state_dict(),path/f"step{step}.pt")
    assert np.isfinite(trace).all()
    columns = ["step","mse","first","early5","late5","increment_energy","state_variance",
               "coupling_mean","coupling_variance","grad","support_grad","coupling_grad"]
    pd.DataFrame(trace,columns=columns).to_csv(path/"train.csv",index=False)
    write(path/"order.json",order)
    write(receipt,dict(definition=definition,parameters=sum(p.numel() for p in net.parameters()),
          updates=len(trace),products={p.name:sha_file(p) for p in path.iterdir() if p!=receipt}))


def restore(path,step):
    file = path/f"step{step}.pt"
    assert read_json(path/"receipt.json")["products"][file.name]==sha_file(file)
    net = CoupledState().cuda().eval()
    net.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def prediction(net,features,mode):
    items,metrics = [],[]
    for a in zip(*(z.split(8) for z in features)):
        delta,state,weights,defect = net(*a,mode,inspect=True)
        mean = delta.mean(dim=2).abs().amax()
        assert mean<2e-8 and defect<2e-5
        items.append(delta.cpu())
        metrics.append(dict(mean_error=mean.item(),state_rms=state.square().mean().sqrt().item(),
                            weight_mean=weights.mean().item(),weight_variance=weights.var().item(),
                            solve_error=defect.item()))
    return torch.cat(items),metrics


def decompose(batch,fixed,delta,mode,fold,seed,scope,step,split):
    y = batch.target-fixed
    e = delta
    energy = e.square().mean(dim=(1,3,4))
    dot = (2*y*e).mean(dim=(1,3,4))
    mse = y.square().mean(dim=(1,3,4))
    dynamic = (y-y.mean(dim=2,keepdim=True)).square().mean(dim=(1,3,4))
    gain = mse-(y-e).square().mean(dim=(1,3,4))
    torch.testing.assert_close(gain,dot-energy,atol=6e-9,rtol=2e-4)
    upper = dot.abs()-energy
    fields = torch.stack((mse,dynamic,dot,energy,gain,upper),dim=-1).tolist()
    return [dict(scope=scope,split=split,fold=fold,seed=seed,arm=mode,checkpoint=step,
                 file=r["file"],group=r["group"],rate=r["rate"],boundary=r["boundary"],lead=t,
                 mse=base,dynamic_mse=d0,twice_alignment=d1,increment_energy=d2,improvement=d3,oracle_lead_sign=d4)
            for r,series in zip(batch.rows,fields) for t,(base,d0,d1,d2,d3,d4) in enumerate(series,1)]


def run(seeds):
    data,groups,archive = data_source()
    direct = DIRECT/"receipt.json"
    witness = read_json(direct)
    pack = CACHE/witness["pack"]
    assert witness["pack_sha256"]==sha_file(pack) and witness["no_stored_future_targets"]
    frozen = torch.load(pack,map_location="cpu",weights_only=True)
    assert frozen["definition"]==witness["definition"]
    for seed in seeds:
        out = OUT/str(seed)
        out.mkdir(parents=True,exist_ok=True)
        definition = out/"definition.json"
        spec = dict(code=sha_file(__file__),model=sha_file(ROOT/"coupled_state.py"),
                    protocol=sha_file(ROOT/"COUPLING_PROTOCOL.md"),data=archive,
                    direct=sha_file(direct),deployed_direct=sha_file(BASE/str(BASE_SEED)/"receipt.json"),
                    seed=seed,steps=list(STEPS),modes=list(MODES))
        if not definition.exists():
            write(definition,spec)
        assert read_json(definition)==spec
        rows,align,verifications,fits = [],[],[],{}
        for f,held in enumerate(groups):
            training,panel,test,ids,scope = fold_data(data,held,f)
            pre = frozen["folds"][f]
            keys = ["file","group","boundary","rate"]
            assert pre["source"]==training["rows"][keys].to_dict("records")
            assert pre["outer"]==test["rows"][keys].to_dict("records") and pre["scope"]==scope
            assert set(training["rows"].group).isdisjoint(test["rows"].group)
            indices = list(range(len(training["c"])))
            train_point,eval_point = pre["source_issue"],pre["outer_issue"]
            legal = features(training,train_point.cuda())
            eval_legal = features(test,eval_point.cuda())
            y = inputs(panel,ids)
            donor = inputs(training,indices)
            order = schedule(training,indices,seed+f)
            rows.extend(dict(r,scope=scope) for r in readouts(y,eval_point,"fixed_direct",0,seed,"measured",f))
            for mode in MODES:
                key = f"{f}/{mode}"
                path = out/key
                train(path,legal,train_point.cuda(),training["y"],order,mode,seed,sha_file(definition))
                fits[key] = sha_file(path/"receipt.json")
                for step in STEPS:
                    net = restore(path,step)
                    delta,checks = prediction(net,eval_legal,mode)
                    verifications.extend(dict(x,mode=mode,fold=f,checkpoint=step,split="outer") for x in checks)
                    rows.extend(dict(r,scope=scope) for r in readouts(y,eval_point+delta,mode,step,seed,"measured",f))
                    align.extend(decompose(y,eval_point,delta,mode,f,seed,scope,step,"outer"))
                    if step==STEPS[-1]:
                        fit_delta,checks = prediction(net,legal,mode)
                        verifications.extend(dict(x,mode=mode,fold=f,checkpoint=step,split="fit") for x in checks)
                        align.extend(decompose(donor,train_point,fit_delta,mode,f,seed,scope,step,"fit"))
                print(seed,f,mode,"trained and verified",flush=True)
        physical = with_columns(pd.DataFrame(rows))
        keys = ["scope","file","boundary","rate","arm","checkpoint"]
        assert not physical.duplicated(keys+["lead"]).any() and physical.groupby(keys).lead.nunique().eq(20).all()
        results = {"physical_leads.csv.gz":physical,"alignment.csv.gz":pd.DataFrame(align),
                   "numeric_state.csv":pd.DataFrame(verifications)}
        for name,table in results.items():
            table.to_csv(out/name,index=False,compression=GZIP if name.endswith(".gz") else None)
        write(out/"receipt.json",dict(definition=sha_file(definition),fits=fits,updates=len(fits)*STEPS[-1],
              new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(out/k) for k in results}))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,choices=(42,7,109),nargs="+",default=[42])
    run(p.parse_args().seeds)
