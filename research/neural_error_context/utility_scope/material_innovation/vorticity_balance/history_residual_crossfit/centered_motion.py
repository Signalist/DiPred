"""Test a neural field whose correction leaves the forecast's window mean fixed."""
import csv

import numpy as np
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import CACHE, sha_file, write
from crossfit_readout import LOCK, ROOT, STEPS, query_inputs, readout, score_rows, source_panel
from episode_data import Support
from leave_file import OUT as LEAVE, SPEC, path
from observed_attention import AttendedResidual
from ridge_data import FOLDS, SCALE
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import schedule

OUT=ROOT/"centered_motion"
SEED=42
ARMS=("crossfit","matched_seen")
MODES=("native","zero")


class DynamicResidual(AttendedResidual):
    def forward(self, *args):
        update,state=super().forward(*args)
        return update-update.mean(2,keepdim=True),state


def fit_centered(z, center, y, order, folder):
    def staged(control, iteration):
        return control/f"step{iteration}.pt"

    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    model=DynamicResidual().cuda()
    note=folder/"receipt.json"
    if not note.exists():
        optim=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        logs=[]
        write(folder/"order.json",order)
        for step,index in enumerate(order,1):
            d,state=model(*(v[index] for v in z))
            err=((center[index]+d-y[index])/SCALE).square()
            loss=err.mean()
            if step==1:
                assert d.abs().max()==0
            optim.zero_grad(set_to_none=True)
            loss.backward()
            g=torch.nn.utils.clip_grad_norm_(model.parameters(),1).item()
            optim.step()
            if step in (1,2) or step%20==0:
                logs.append((step,loss.item(),g,d.square().mean().item(),state.var().item()))
            if step in STEPS:
                save(model.state_dict(),staged(folder,step))
        assert np.isfinite(logs).all() and logs[1][2]>0
        with (folder/"train.csv").open("w") as f:
            writer=csv.writer(f)
            writer.writerow(("step","scaled_mse","gradient","correction_m_s2","state_variance"))
            writer.writerows(logs)
        write(note,dict(definition=sha_file(OUT/"definition.json"),order=sha_file(folder/"order.json"),
                        logs=sha_file(folder/"train.csv"),params=sum(p.numel() for p in model.parameters()),
                        weights={str(s):sha_file(staged(folder,s)) for s in STEPS},updates=STEPS[-1]))
    else:
        assert read_json(folder/"order.json")==order
    proof=read_json(note)
    assert proof["definition"]==sha_file(OUT/"definition.json")
    return model.eval(),proof["weights"]


def compare(a,b,anchors,train_support,held_support,f):
    fk,fv=train_support
    hk,hv=held_support
    order=schedule(list(range(len(a.rows))),SEED)
    models={}
    for arm in ARMS:
        for mode in MODES:
            inputs=query_inputs(a,anchors[arm],fk,fv,mode)
            models[(arm,mode)]=fit_centered(inputs,anchors[arm],a.target,order,OUT/f"{f}_{arm}_{mode}")
            print(f,arm,mode,"fit",flush=True)
    raw=[]
    for step in STEPS:
        values={"frozen_history":b.anchor.cpu()}
        for arm in ARMS:
            for mode in MODES:
                m,weights=models[(arm,mode)]
                weight=OUT/f"{f}_{arm}_{mode}"/f"step{step}.pt"
                assert weights[str(step)]==sha_file(weight)
                m.load_state_dict(torch.load(weight,map_location="cuda",weights_only=True))
                z=query_inputs(b,b.anchor,hk,hv,mode)
                with torch.no_grad():
                    update=m(*z)[0]
                    assert update.mean(2).abs().max().item()<1e-7
                    values[f"centered_{arm}_{mode}"]=(b.anchor+update).cpu()
                values[f"free_{arm}_{mode}"]=readout(z,b.anchor,path(f,arm,mode),step)
        raw.extend(score_rows(b,values,SEED,step))
    return raw


def summary(raw):
    result=[]
    for rate,rows in ((0,raw),*raw.groupby("rate")):
        for step,x in rows.groupby("checkpoint"):
            for metric in METRICS:
                wide=x.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(wide)==16
                for arm in ARMS:
                    native=f"centered_{arm}_native"
                    for ref in (f"centered_{arm}_zero",f"free_{arm}_native","frozen_history"):
                        result.append(dict(rate=rate,checkpoint=step,metric=metric,arm=native,
                                           reference=ref,**boot(wide[[native,ref]],gain)))
    return pd.DataFrame(result)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    key=OUT/"definition.json"
    base=LEAVE/"anchor_issue.json"
    state=dict(code=sha_file(__file__),protocol=sha_file(ROOT/"DYNAMIC_ONLY.md"),anchors=sha_file(base),
               previous_lock=sha_file(LOCK),seed=SEED,native_calls=0)
    if key.exists():
        assert state==read_json(key)
    else:
        write(key,state)
    ref=read_json(base)
    p=CACHE/f"dipred-file-omission-{sha_file(SPEC)[:19]}.pt"
    assert ref["mapping"]==sha_file(SPEC) and ref["tensor"]==sha_file(p)
    anchors=torch.load(p,map_location="cpu",weights_only=False)
    blob,y,frozen=binding()
    helper=Support()
    result=[]
    for f in range(len(FOLDS)):
        result.extend(compare(*source_panel(blob,y,frozen,anchors,helper,f),f))
    raw=pd.DataFrame(result)
    ids=["file","origin","rate","arm","checkpoint"]
    assert not raw.duplicated([*ids,"lead"]).any() and raw.groupby(ids).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    table=summary(raw)
    table.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(definition=sha_file(key),rows=len(raw),updates=3840,
        models={p.parent.name:sha_file(p) for p in OUT.glob("*/receipt.json")},
        products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(table.query('rate==0 and checkpoint==320 and (metric=="mse" or metric=="dynamic")')
          [["metric","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
