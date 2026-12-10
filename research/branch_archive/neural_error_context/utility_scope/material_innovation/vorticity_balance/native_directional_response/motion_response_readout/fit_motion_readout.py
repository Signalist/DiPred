"""Learn a physical residual in matched forecast and history-motion spaces."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from audit_free_increments import diagnostics
from audit_local_opportunity import blocks,direction,physical
from data_band import MatchedWindows
from density_model import CoverageModel,predict,prepare
from episode_model import UNIT
from fit_broad_coverage import ANCHOR_LABEL,load_supervision
from fit_dictionary import BASIS,COVERAGE,EXPERTS,batches
from fit_dynamics import measure
from fit_horizon_state import save_receipt,verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX,auxiliary
from hidden_cache import HiddenArchive,tensor_keys
from intersection import defect,field,orthogonal,patches
from issue_direction_panel import TAG
from issue_motion_source import OUT as SOURCE,ROOT,load as load_motion
from prepare_broad_context import OUT as CONTEXT,load_context
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from train_prefix import configure

ARMS = ("propagated","raw_motion","shifted","free")
OUT = ROOT/"fits"
STEPS = (240,480)


@dataclass
class Inputs:
    base: object
    first: torch.Tensor
    second: dict

    @property
    def anchor(self):
        return self.base.anchor

    def __len__(self):
        return len(self.base)


def prepare_motion(base, vectors):
    def outside(x):
        return blocks(field(orthogonal(patches(x).double(),base.axes),x))
    first = direction(outside(vectors["probe"]))
    second = {}
    options = dict(propagated=vectors["jvp"],raw_motion=vectors["raw"],
                   shifted=vectors["jvp"].roll(vectors["jvp"].shape[-1]//4,dims=-1))
    for k,x in options.items():
        p = outside(x)
        second[k] = direction(p-(p*first).sum(-1,keepdim=True)*first)
        assert (first*second[k]).sum(-1).abs().max()<1e-8
    return Inputs(base,first,second)


class MotionReadout(CoverageModel):
    def forward(self,x,ids,arm):
        output,delta,state = super().forward(x.base,ids,"paired_error")
        if arm=="free":
            return output,delta,state
        a,b = x.first[ids],x.second[arm][ids]
        z = blocks(delta)
        change = (z*a).sum(-1,keepdim=True)*a+(z*b).sum(-1,keepdim=True)*b
        v = physical(change,delta)
        return x.anchor[ids]+v,v,state


def order(rows, seed):
    rng = np.random.default_rng(seed)
    pool = []
    for _,original in rows.groupby("file"):
        pairs = [x.sort_values("rate").index.tolist() for _,x in original.groupby("boundary")]
        assert all(rows.iloc[ids].rate.to_list()==[1,2] for ids in pairs)
        pool.append(pairs)
    return np.array([[v for original in rng.choice(len(pool),4,replace=False)
                      for v in pool[original][rng.integers(len(pool[original]))]] for _ in range(STEPS[-1])])


def train(path, data, truth, choices, held, arm, seed, definition):
    if path and (path/"receipt.json").is_file():
        assert verify(path)["definition"]==definition
        return
    if path:
        path.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = MotionReadout().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.001)
    raw,valid = [],[]
    start = perf_counter()
    for step,batch in enumerate(choices,1):
        ids = torch.as_tensor(batch,device=truth.device)
        point,delta,state = model(data,ids,arm)
        err = (point-truth[ids]).square()
        opt.zero_grad(set_to_none=True)
        (err.mean()/UNIT**2).backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head,query,value = (m.weight.grad.norm() for m in (model.decode[-1],model.query[0],model.value[0]))
        if step==1:
            assert torch.equal(point,data.anchor[ids]) and head>0
        if step==2:
            assert query>0 and value>0
        opt.step()
        measured = (err.mean(),err[:,:,0].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),
                    delta.square().mean(),state.var(unbiased=False),grad,head,query,value)
        raw.append([step,perf_counter()-start,*torch.stack(measured).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(),path/f"step{step}.pt")
        if path and step%48==0:
            for panel,inputs in held:
                estimate,action = predict(model,inputs,arm)
                max_dot = defect(action,inputs.base.axes)[1]
                assert max_dot<2e-7
                valid.append([step,*measure(panel,estimate),max_dot])
    header = ("step","seconds","mse","first","early5","late5","action_energy","state_variance",
              "gradient","head_grad","query_grad","support_grad")
    log = pd.DataFrame(raw,columns=header)
    assert np.isfinite(log.to_numpy()).all()
    if not path:
        print(f"{arm}: exact zero increment and active state gradients",flush=True)
        return
    log.to_csv(path/"train.csv",index=False)
    columns = ("step","mse","mse_2_20","first","early5","late5","orthogonal_defect")
    pd.DataFrame(valid,columns=columns).to_csv(path/"validation.csv",index=False)
    save_receipt(path,"receipt.json",definition=definition,arm=arm,seed=seed,updates=len(choices),
                 examples=choices.size,parameters=sum(v.numel() for v in model.parameters()))


def restore(path,step):
    name = f"step{step}.pt"
    assert sha_file(path/name)==read_json(path/"receipt.json")["products"][name]
    model = MotionReadout().cuda().eval()
    model.load_state_dict(torch.load(path/name,map_location="cpu",weights_only=True))
    return model


def run(smoke,seed):
    source = verify(SOURCE)
    assert source["code"]==sha_file(ROOT/"issue_motion_source.py") and source["future_target_reads"]==0
    rows = checked(CONTEXT,"source_roster.csv")
    y = load_supervision()
    phases = MatchedWindows()
    cache = HiddenArchive()
    cov,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    work = OUT/str(seed)
    spec = work/"definition.json"
    setup = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
                 source=sha_file(SOURCE/"receipt.json"),data=phases.provenance,arms=list(ARMS),
                 center=sha_file(EXPERTS/"receipt.json"),seed=seed,checkpoints=list(STEPS))
    if not smoke:
        work.mkdir(exist_ok=True,parents=True)
        if not spec.is_file():
            write(spec,setup)
        assert read_json(spec)==setup
    observations,metrics,tables,products = [],[],[],{}
    for fold,groups in enumerate(FOLDS):
        roster = rows[rows.fold.eq(fold)].reset_index(drop=True)
        x,ids = load_context(fold,"cuda")
        directions = load_motion(fold,"cuda")
        assert directions["ids"]==ids==roster.source_row.to_list() and set(roster.group).isdisjoint(groups)
        targets = y["y"][ids].to(x.anchor)
        prepared = prepare_motion(x,directions["train"])
        draws = order(roster,seed+fold)
        if smoke:
            for arm in ARMS:
                train(None,prepared,targets,draws[:5],[],arm,seed,None)
            return
        _,_,_,panels = batches(phases,cache,fold,cov,basis,experts)
        panel,item,p = next(q for q in panels if q[0].scope==TAG)
        index = pd.Series(range(len(directions["held_hash"])),index=directions["held_hash"])
        indices = index.loc[tensor_keys(panel.data["x"])].to_list()
        fixed = prepare(item,p,panel.data["x"],auxiliary(fold,aux))
        dev = prepare_motion(fixed,{k:v[indices] for k,v in directions["held"].items()})
        records(observations,panel,fold,ANCHOR_LABEL,0,seed,p.cpu())
        tables.append(pd.DataFrame(dict(fold=fold,step=np.repeat(np.arange(1,481),8),
                                       slot=np.tile(np.arange(8),480),window=draws.flatten(),
                                       source_row=roster.source_row.iloc[draws.flatten()].to_numpy())))
        for arm in ARMS:
            name = f"{fold}/{arm}"
            path = work/name
            train(path,prepared,targets,draws,[(panel,dev)],arm,seed,sha_file(spec))
            products[name] = sha_file(path/"receipt.json")
            for step in STEPS:
                point,adj = predict(restore(path,step),dev,arm)
                records(observations,panel,fold,arm,step,seed,point.cpu())
                if step==STEPS[-1]:
                    diagnostics(metrics,panel,arm,fold,panel.data["y"]-p,adj)
            print(f"Fold {fold} {arm} trained {len(draws)} steps on {len(roster)} source windows",flush=True)
    with_columns(pd.DataFrame(observations)).to_csv(work/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(metrics,ignore_index=True).to_csv(work/"action_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(tables,ignore_index=True).to_csv(work/"draws.csv.gz",index=False,compression=GZIP)
    save_receipt(work,"receipt.json",definition=sha_file(spec),products_by_fit=products,
                 updates=len(products)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--seed",type=int,default=42)
    options = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run(options.smoke,options.seed)
