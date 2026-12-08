"""Train the fixed strong-point correction under matched phase and error controls."""

from phase_regime_data import ARMS, REFERENCES, ROOT, descriptors, load, order

import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from physical_metrics import rows as physical_rows

OUT = ROOT/"fits"
STEPS = (240,480)
GZIP = dict(method="gzip",mtime=0)


def trusted(folder,name):
    m = json.loads((folder/"receipt.json").read_text())
    assert digest(folder/name)==m["products"][name]
    return m


def save(folder,**kwargs):
    products = {p.name:digest(p) for p in folder.iterdir() if p.is_file() and p.name!="receipt.json"}
    write(folder/"receipt.json",dict(**kwargs,products=products))


def training(folder,pack,truth,scales,draw,arm,seed,identity,steps):
    if (folder/"receipt.json").is_file():
        receipt = trusted(folder,"train.csv")
        assert receipt["definition"]==identity
        return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(seed)
    model = PhaseHead(pack.shared.shape[1]).cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    log = []
    start = perf_counter()
    for step,choice in enumerate(draw,1):
        idx = torch.as_tensor(choice,device=truth.device)
        p,delta,state,attention = model(pack,idx,arm)
        e = p-truth[idx]
        lead = e.square().mean((1,3,4))
        loss = (lead.mean(1)/scales[idx]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        layers = (model.mean_head,model.dynamic_head,model.fields[0],model.keys,model.values)
        gradient = [z.weight.grad.norm() for z in layers]
        if step==1:
            assert torch.equal(p,pack.anchor[idx]) and min(gradient[:2])>0
        if step==2:
            assert min(gradient)>0
        opt.step()
        slope = (2*(truth[idx]-pack.anchor[idx])*delta).mean()
        entropy = -(attention*(attention+1e-10).log()).sum(2).mean()
        v = (loss,lead.mean(),lead[:,0].mean(),lead[:,:5].mean(),lead[:,-5:].mean(),delta.square().mean(),
             slope,state.var(unbiased=False),entropy,norm,*gradient)
        log.append([step,perf_counter()-start,*torch.stack(v).detach().cpu().tolist()])
        if step in steps:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    names = ("step","seconds","objective","mse","first","first5","last5","action_energy","twice_alignment",
             "state_variance","attention_entropy","gradient","mean_head","dynamic_head","query_grad","key_grad","value_grad")
    trace = pd.DataFrame(log,columns=names)
    assert np.isfinite(trace.to_numpy()).all()
    trace.to_csv(folder/"train.csv",index=False)
    save(folder,definition=identity,arm=arm,seed=seed,steps=len(draw),windows_presented=draw.size,
         original_windows=len(np.unique(draw)),parameters=sum(q.numel() for q in model.parameters()),
         new_native_denoises=0)


@torch.inference_mode()
def output_rows(result,rows,arm,checkpoint,seed,point,truth,base):
    meta = rows.assign(checkpoint=checkpoint,seed=seed).to_dict("records")
    result.extend(physical_rows(meta,arm,point,truth,base))


def points(raw):
    keys = ["phase","panel","role","domain","file","member","origin","rate","stratum","arm","checkpoint","seed"]
    table = raw.groupby(keys,dropna=False)[
        ["mse","mean_field","dynamic","lag1","lag4","fluctuation","fluct_corr","target_fluctuation"]].mean()
    for name,ids in (("first",raw.lead.eq(1)),("early5",raw.lead.le(5)),("late5",raw.lead.ge(16))):
        table[name] = raw[ids].groupby(keys,dropna=False).mse.mean()
    return table.reset_index()


@torch.inference_mode()
def package(fields,metadata,anchor):
    x,b,n,h,e = (fields[k].cuda() for k in ("x",anchor,"native","strict_history","error"))
    return descriptors(x,b,n,h,e,metadata.rate.to_numpy())


def run(seed,smoke):
    rows,f,repeats,records = load()
    fixed = trusted(COVERAGE,"roster.csv.gz")
    archived = pd.read_csv(COVERAGE/"roster.csv.gz")
    assert rows.input_sha256.tolist()==archived.input_sha256.tolist()
    assert rows.target_sha256.tolist()==archived.target_sha256.tolist()
    assert fixed["source_rows"]==sum(rows.phase.eq("fit")) and fixed["fit_removed"]==len(repeats)
    out = ROOT/"smoke" if smoke else OUT/str(seed)
    out.mkdir(parents=True,exist_ok=True)
    code = ("PROTOCOL.md","phase_corrector.py","phase_regime_data.py","fit_phase.py")
    spec = out/"definition.json"
    write(spec,dict(code={p:digest(ROOT/p) for p in code},coverage=digest(COVERAGE/"receipt.json"),
                    data=records,seed=seed,anchor=fixed["anchor"],smoke=smoke,
                    native_issue_steps=[99,66,33,0],arms=ARMS))
    src,dev = (np.flatnonzero(rows.phase.eq(k)) for k in ("fit","development"))
    fit = rows.iloc[src].reset_index(drop=True)
    held = rows.iloc[dev].reset_index(drop=True)
    dataset = {k:v[src] for k,v in f.items()}
    t = {k:v[dev] for k,v in f.items()}
    train,development = package(dataset,fit,fixed["anchor"]),package(t,held,fixed["anchor"])
    truth = dataset["y"].cuda()
    batch = order(fit,8 if smoke else STEPS[-1],seed)
    assert all(len(set(x))==8 for x in batch)
    weights = truth.new_tensor([fixed["fixed_risk"][k] for k in fit.domain])
    saves = () if smoke else STEPS
    draws = pd.DataFrame(batch).stack().reset_index(name="source_index")
    draws.to_csv(out/"draws.csv.gz",index=False,compression=GZIP)
    outputs,fit_log,trained = [],[],{}
    if saves:
        for ref in (*REFERENCES,"frozen_point"):
            velocity = t[fixed["anchor"] if ref=="frozen_point" else ref]
            output_rows(outputs,held,ref,0,seed,velocity,t["y"],development.anchor.cpu())
    for arm in ARMS:
        folder = out/arm
        training(folder,train,truth,weights,batch,arm,seed,digest(spec),saves)
        trained[arm] = digest(folder/"receipt.json")
        for stage in saves:
            path = folder/f"step{stage}.pt"
            trusted(folder,path.name)
            model = PhaseHead(train.shared.shape[1]).cuda().eval()
            model.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            result = predict(model,development,arm).cpu()
            output_rows(outputs,held,arm,stage,seed,result,t["y"],development.anchor.cpu())
            on_fit = predict(model,train,arm)
            squared = (on_fit-truth).square().mean((1,3,4)).cpu().numpy()
            p = fit[["domain","file","member","origin","rate","panel"]].reset_index(drop=True)
            fit_log.extend(p.assign(arm=arm,checkpoint=stage,lead=i+1,mse=squared[:,i]) for i in range(20))
        print(f"{arm}: {len(batch)} matched source updates.",flush=True)
    if outputs:
        raw = pd.DataFrame(outputs)
        raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
        points(raw).to_csv(out/"windows.csv.gz",index=False,compression=GZIP)
        pd.concat(fit_log,ignore_index=True).to_csv(out/"source_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(spec),fits=trained,new_native_denoises=0,new_confirmation_opened=0,
         no_held_selection=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke)
