"""Train paired local readouts on actual physical residuals, not oracle coefficients."""
import csv
import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire import save
from acquire_poitiers import sha_file, write
from block_utility import untiles
from condition_issue import RECEIPT as TANGENT, load_tangents
from condition_readout import ready, support_fields
from episode_data import Support
from issue_history_response import RECEIPT, ROOT, load_responses
from load_signal import measured_fold, source_provenance
from native_opportunity import tiles
from observed_attention import rows as physical_rows
from response_geometry import OUT as GEOMETRY, fields
from ridge_data import FOLDS, SCALE, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT = ROOT / "fit"
LOCK = OUT / "definition.json"
SEED = 42
CHECKPOINTS = (160,320)
CANDIDATES = {"native_response":"native_tangent","point_response":"native_point",
              "mistimed_response":"mistimed_tangent","zero_native":"upstream_secant"}
REFERENCES = (*tuple(CANDIDATES)[1:], "source_scalar", "fixed_history", "native", "simple_refit", "strong_direct",
              "ordinary_ridge", "empirical", "fforma6")


class Readout(nn.Sequential):
    def __init__(self, inputs):
        last=nn.Conv3d(16,2,1)
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        super().__init__(nn.Conv3d(inputs,16,1),nn.SiLU(),last,nn.Tanh())


def patches(x):
    return tiles(x).unflatten(1,(5,4)).transpose(2,3).flatten(3)


def layback(x):
    return untiles(x.unflatten(-1,(4,128)).transpose(2,3).flatten(1,2).contiguous())


def features(q,d):
    queries,keys,aux=q
    n=len(d)
    def pool(v, dims):
        return F.avg_pool3d(v,dims).reshape(n,-1,4,8).unsqueeze(2).expand(-1,-1,5,-1,-1)
    moments=F.avg_pool3d(torch.cat((d[:,0],d[:,1]),1)/SCALE,(4,8,8))
    return torch.cat((F.avg_pool3d(queries,(4,4,4)),pool(keys,(4,4,4)),pool(aux,(1,4,4)),moments),1).contiguous()


def design(q,keys,helper):
    powers={k:patches(v.double()) for k,v in keys.items()}
    background=[]
    for tag in ("upstream_difference","proxy_difference","history_secant"):
        d=powers[tag]
        d=d-sum((d*w).sum(-1,keepdim=True)*w for w in background)
        background.append(d/d.norm(dim=-1,keepdim=True).clamp_min(1e-9))
    a=background[-1]
    local=support_fields(q.observed,helper)
    result={}
    for arm, key in CANDIDATES.items():
        d=powers[key]
        d=d-sum((d*w).sum(-1,keepdim=True)*w for w in background)
        norm=d.norm(dim=-1,keepdim=True)
        d=d/norm.clamp_min(1e-9)
        assert (a*d).sum(-1).abs().max().item()<1e-5
        vectors=torch.stack((layback(a),layback(d)),dim=1).float()*(.05*np.sqrt(512))
        query=ready(q,vectors[:,1],"zero_native" if arm=="zero_native" else "aligned",local)
        result[arm]=features(query,vectors),vectors
    return result


def action(v,a):
    expanded=a.repeat_interleave(4,3).repeat_interleave(8,4).repeat_interleave(8,5)
    return (expanded*v).sum(1)


def forward(model,z,v):
    a=model(z).unsqueeze(2)
    return action(v,a),a


def fit(z,v,batch,order,folder):
    folder.mkdir(exist_ok=True)
    note=folder/"receipt.json"
    if note.exists():
        q=read_json(note)
        assert q["lock"]==sha_file(LOCK) and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==identity for k,identity in q["products"].items())
        return
    torch.manual_seed(SEED)
    model=Readout(z.shape[1]).cuda()
    opt=torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=5e-4)
    log=[]
    for step,ix in enumerate(order,1):
        d,a=forward(model,z[ix],v[ix])
        if step==1:
            assert d.abs().max()==0
        sq=((batch.anchor[ix]+d-batch.target[ix])/SCALE).square()
        loss=sq.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1).item()
        hidden=model[0].weight.grad.norm().item()
        opt.step()
        if step in (1,2) or step%20==0:
            log.append((step,loss.item(),g,hidden,a.var().item(),d.square().mean().item(),
                        sq[:,:,:1].mean().item(),sq[:,:,:5].mean().item(),sq[:,:,-5:].mean().item()))
        if step in CHECKPOINTS:
            save(model.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(log).all() and log[1][3]>0
    with (folder/"training.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow(("step","loss","gradient","hidden_gradient","coefficient_var","update_energy","first","early5","late5"))
        w.writerows(log)
    write(folder/"order.json",order)
    write(note,dict(lock=sha_file(LOCK),parameters=sum(p.numel() for p in model.parameters()),
          updates=len(order),draws=sum(len(b) for b in order),
          products={p.name:sha_file(p) for p in folder.iterdir()}))


@torch.no_grad()
def replay(folder,z,v,step):
    p=folder/f"step{step}.pt"
    note=read_json(folder/"receipt.json")
    assert note["lock"]==sha_file(LOCK) and note["products"][p.name]==sha_file(p)
    model=Readout(z.shape[1]).cuda().eval()
    model.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    return forward(model,z,v)[0]


def scalar(v,b):
    e=b.target.double()-b.anchor.double()
    directions=v.double().flatten(2)
    names=[r["file"] for r in b.rows]
    w=e.new_tensor([1/names.count(name) for name in names])
    matrix=(directions @ directions.transpose(1,2))*w[:,None,None]
    score=(directions @ e.flatten(1).unsqueeze(-1))*w[:,None,None]
    coef=torch.linalg.solve(matrix.sum(0),score.sum(0)).flatten()
    return coef


def report(raw):
    results=[]
    for (r,step),q in pd.concat((raw,raw.assign(rate=0))).groupby(["rate","checkpoint"]):
        for metric in METRICS:
            table=q.groupby(["group","file","arm"])[metric].mean().unstack()
            assert len(table)==16
            for candidate in ("native_response","zero_native","point_response"):
                for ref in REFERENCES:
                    if candidate!=ref:
                        results.append(dict(rate=r, checkpoint=step, metric=metric, arm=candidate,
                                            reference=ref, **boot(table[[candidate,ref]],gain)))
    tab=pd.DataFrame(results)
    tab.to_csv(OUT/"paired.csv", index=False)
    print(tab.query('checkpoint==320 and rate==0 and arm=="native_response" and metric in ["mse","dynamic"]')
          [["metric","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    definition=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"READOUT.md"),geometry=sha_file(GEOMETRY/"receipt.json"),
                    scopes=source_provenance(),history=sha_file(RECEIPT),tangent=sha_file(TANGENT),
                    readout=sha_file(Path(inspect.getfile(ready))),seed=SEED,steps=list(CHECKPOINTS),arms=CANDIDATES)
    if LOCK.exists():
        assert read_json(LOCK)==definition
    else:
        write(LOCK,definition)
    blob,y,previous=binding()
    h=load_responses()
    b=load_tangents()
    assert blob["rows"]==h["rows"]==b["rows"]
    partner=Support()
    rows,coefficients=[],{}
    for fold,group in enumerate(FOLDS):
        ids=fold_arrays(blob["rows"],group)
        source,held=[measured_fold(blob,y,previous,fold,42,True,k) for k in ("fit","held")]
        panel=[]
        for part,i in zip((source,held),ids):
            panel.append(design(part,fields(part,b["fields"]["aligned"][i].cuda(),{k:h[k][i].cuda() for k in ("strong_history","upstream_history")}),partner))
        prepared,unseen=panel
        order=schedule(list(range(len(source.rows))),SEED)
        assert len(order)==CHECKPOINTS[-1]
        for arm,(z,v) in prepared.items():
            fit(z,v,source,order,OUT/f"fold{fold}_{arm}")
        values={k:v.cpu() for k,v in held.competitors.items()}
        coefficients[str(fold)]=scalar(prepared["native_response"][1],source).cpu().tolist()
        a=held.anchor.new_tensor(coefficients[str(fold)]).reshape(1,2,1,1,1,1).expand(len(held.rows),-1,-1,5,4,8)
        reference=action(unseen["native_response"][1],a)
        values.update(fixed_history=held.anchor.cpu(), native=held.native.cpu(),
                      source_scalar=(held.anchor+reference).cpu())
        for step in CHECKPOINTS:
            for arm,(z,v) in unseen.items():
                values[arm]=(held.anchor+replay(OUT/f"fold{fold}_{arm}",z,v,step)).cpu()
            rows.extend(physical_rows(held,values,SEED,step))
        print("finished fold",fold,flush=True)
    leads=pd.DataFrame(rows)
    keys=["file","origin","rate","arm","checkpoint"]
    assert leads.groupby(keys).lead.nunique().eq(20).all() and not leads.duplicated([*keys,"lead"]).any()
    leads=leads.assign(first=leads.mse.where(leads.lead.eq(1)),early5=leads.mse.where(leads.lead.le(5)),
                       late5=leads.mse.where(leads.lead.ge(16)))
    leads.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    report(leads)
    write(OUT/"receipt.json",dict(lock=sha_file(LOCK),rows=len(leads),models=len(CANDIDATES)*len(FOLDS),
          updates=len(CANDIDATES)*len(FOLDS)*CHECKPOINTS[-1],source_coefficients=coefficients,new_native_denoises=0,
          fits={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")},
          products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))


if __name__=="__main__":
    main()
