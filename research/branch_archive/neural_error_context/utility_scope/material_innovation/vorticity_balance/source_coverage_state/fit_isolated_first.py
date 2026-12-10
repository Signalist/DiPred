"""Replicate the broad-source strong arm and isolate lead one's output coordinates."""
from types import SimpleNamespace

import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file,write
from clean_direct import issue
from coverage_data import Banks,Orders,PLAN
import fit_coverage as core
import fit_strong_anchor as strong
from fit_rotating import model_input
from episode_data import Support
from prepare_coverage import CACHE,ROOT
from rotating_model import RotatingState
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

OUT=ROOT/"isolated_fit"
SPEC=ROOT/"isolated_fit_definition.json"
PLAN_ARMS=((strong.ANCHOR,"regular","k4",7),(strong.ANCHOR,"regular","parallel",7),
           (strong.ANCHOR,"regular","k4",109),(strong.ANCHOR,"regular","parallel",109),
           (strong.ANCHOR,"isolated","parallel",42),
           ("prior_final","regular","parallel",42),("prior_final","isolated","parallel",42))


def isolate(raw):
    first=raw[:,:,:1]
    rest=raw[:,:,1:]
    return torch.cat((first,rest-rest.mean(2,keepdim=True)-first/rest.size(2)),2)


class IsolatedState(RotatingState):
    def __init__(self):
        super().__init__()
        self.head.register_forward_hook(lambda _,inputs,raw:isolate(raw))


def check_decoder():
    test=torch.randn(2,32,20,4,5,requires_grad=True)
    out=isolate(test)
    assert torch.equal(out[:,:,:1],test[:,:,:1]) and out.mean(2).abs().max()<6e-7
    grad,=torch.autograd.grad(out[:,:,:1].sum(),test)
    assert torch.all(grad[:,:,:1].eq(1)) and not grad[:,:,1:].count_nonzero()
    centered=test-test.mean(2,keepdim=True)
    torch.testing.assert_close(isolate(centered),centered,rtol=2e-5,atol=2e-6)
    torch.manual_seed(42)
    plain=RotatingState()
    torch.manual_seed(42)
    split=IsolatedState()
    assert all(torch.equal(x,split.state_dict()[k]) for k,x in plain.state_dict().items())


@torch.no_grad()
def prior_inputs(banks,spec):
    cache=CACHE/"isolated_prior_features.pt"
    identity=CACHE/"isolated_prior_features.json"
    if identity.exists():
        note=read_json(identity)
        assert note==dict(definition=sha_file(spec),cache=sha_file(cache))
        return torch.load(cache,map_location="cpu",weights_only=False)
    features={}
    helper=Support()
    for split,pack in banks.panels.items():
        rows,raw,refs=pack
        prior=refs["prior_final"]
        proxy=issue(pack,core.PURE)
        q=[]
        for i in range(0,len(rows),8):
            s=slice(i,i+8)
            rate=torch.as_tensor(rows.iloc[s].rate.to_numpy(),device="cuda")
            values=model_input(raw["x"][s].cuda(),prior[s].cuda(),proxy[s].cuda(),refs["native"][s].cuda(),rate,helper)
            q.append(tuple(t.cpu() for t in values))
        features[split]=dict(query={core.BASE:tuple(torch.cat(r) for r in zip(*q))},native_direct=prior)
    stage=cache.with_suffix(".tmp")
    torch.save(features,stage)
    stage.replace(cache)
    write(identity,dict(definition=sha_file(spec),cache=sha_file(cache)))
    return features


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    check_decoder()
    spec=dict(code=sha_file(__file__),method=sha_file(ROOT.parent/"rotating_residual_state"/"rotating_model.py"),
              protocol=sha_file(ROOT/"ISOLATED_FIRST.md"),main_definition=sha_file(strong.SPEC),
              coverage=sha_file(ROOT/"coverage_source.json"),group_plan=sha_file(PLAN),arms=[list(a) for a in PLAN_ARMS],
              upstream=sha_file(strong.OUT/"receipt.json"),native_denoises_per_issued_candidate=4)
    if SPEC.exists():
        assert read_json(SPEC)==spec
    else:
        write(SPEC,spec)
    b=Banks()
    cov={strong.ANCHOR:strong.inputs(b,read_json(strong.SPEC)),"prior_final":prior_inputs(b,SPEC)}
    core.DEFINITION=SPEC
    training,targets,_=b.panels["train"]
    table,ys,_=b.panels["held"]
    labels=table.to_dict("records")
    for row in labels:
        row["actual_dt_s"]=row.get("dt",float("nan"))
        row["source_equivalent_dt_s"]=row["actual_dt_s"]
        row["case"]=str(row["group"])
        for k in ("dt","boundary"):
            if pd.isna(row.get(k)):
                row.pop(k,None)
    ground=ys["y"]
    meta=SimpleNamespace(rows=labels,target=ground,mask=torch.ones_like(ground[:,0],dtype=torch.bool))
    orders={}
    for seed in (42,7,109):
        sampler=Orders(training,b,"broad",seed)
        orders[seed]=[sampler.draw() for _ in range(core.STEPS[-1])]
    assert orders[42]==read_json(strong.OUT/"broad/k4/order.json")
    rows=[]
    stats=[]
    models={}
    for anchor,layout,arm,seed in PLAN_ARMS:
        key=f"{anchor}/{layout}/{seed}/{arm}"
        path=OUT/key
        core.RotatingState=IsolatedState if layout=="isolated" else RotatingState
        core.train(arm,cov[anchor]["train"],targets["y"],orders[seed],path,seed)
        models[key]=sha_file(path/"receipt.json")
        for step in core.STEPS:
            pre,diag=core.score_fit("held",arm,path,ground,cov[anchor]["held"],labels,step,seed)
            stats.extend(dict(v,anchor=anchor,layout=layout) for v in diag)
            rows.extend(dict(v,anchor=anchor,layout=layout) for v in core.records(meta,pre,"broad",arm,step,seed))
        print(key,"scored",flush=True)
    q=pd.DataFrame(rows)
    keys=["domain","file","rate","origin","member","anchor","layout","arm","seed","checkpoint"]
    assert not q.duplicated([*keys,"lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q=q.assign(first=q.mse.where(q.lead.eq(1)),early5=q.mse.where(q.lead.le(5)),late5=q.mse.where(q.lead.ge(16)))
    q.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(stats).to_csv(OUT/"utility.csv.gz",index=False,compression=GZIP)
    write(OUT/"receipt.json",dict(definition=sha_file(SPEC),fits=models,lead_rows=len(q),updates=len(models)*core.STEPS[-1],
          optimization_anchor_reads_held=0,new_native_denoises=0,products={p.name:sha_file(p) for p in OUT.glob("*.csv.gz")}))


if __name__=="__main__":
    main()
