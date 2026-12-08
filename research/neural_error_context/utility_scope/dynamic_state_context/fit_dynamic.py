"""Run the matched complete-window dynamic state experiment on registered data."""

from dynamic_corrector import ARMS, RECEIVER_PATH, DynamicState, forecast, package, restore

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from context_data import load_groups
from fit_parity import REFERENCES as PREVIOUS_REFERENCES, parity_pack, replay_model
from fit_phase import GZIP, output_rows, save, trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_regime_data import order

HERE = Path(__file__).resolve().parent
SEED = 42
STAGES = (120,240,480)
PARITY = HERE.parent/"conditional_observed_context"/"parity"/"odd_aligned"
REFERENCES = ("past_mean","persistence",*PREVIOUS_REFERENCES)


def setup():
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def check(folder,stamp,stages):
    if not (folder/"receipt.json").is_file():
        return False
    receipt = trusted(folder,"train.csv")
    assert receipt["definition"]==stamp
    if not all((folder/f"step{s}.pt").is_file() for s in stages):
        return False
    for s in stages:
        trusted(folder,f"step{s}.pt")
    return True


def fit(folder,arm,pack,truth,scale,draw,stages,stamp,seed):
    if check(folder,stamp,stages):
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(seed)
    net = DynamicState(pack.issued.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.001)
    started = perf_counter()
    records = []
    for step,selected in enumerate(draw,1):
        index = torch.as_tensor(selected,device=truth.device)
        p,d,z,feat = net(pack,index,arm)
        e = (p-truth[index]).square().mean((1,3,4))
        loss = (e.mean(1)/scale[index]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        layers = (net.head,net.context[0],net.init,net.key_value,net.query,net.cell,net.stem[0])
        grads = [m.weight.grad.norm() for m in layers]
        if step==1:
            assert torch.equal(p,pack.base[index]) and grads[0]>0
        if step==2:
            assert min(grads)>0
        opt.step()
        drift = d.mean(2).abs().max()
        dot = (2*(truth[index]-pack.base[index])*d).mean()
        metrics = (loss,e.mean(),e[:,0].mean(),e[:,:5].mean(),e[:,-5:].mean(),d.square().mean(),
                   dot,drift,z.var(unbiased=False),feat.var(unbiased=False),grad,*grads)
        records.append([step,perf_counter()-started,*torch.stack(metrics).detach().cpu().tolist()])
        if step in stages:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    columns = ("step","seconds","objective","mse","first","first5","last5","action_energy","twice_alignment",
               "mean_drift","state_variance","feature_variance","gradient","head_grad","context_grad","init_grad",
               "key_value_grad","query_grad","cell_grad","stem_grad")
    raw = pd.DataFrame(records,columns=columns)
    assert np.isfinite(raw.to_numpy()).all() and raw.mean_drift.max()<1e-7
    raw.to_csv(folder/"train.csv",index=False)
    save(folder,definition=stamp,arm=arm,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
         frozen_parameters=30768,updates=len(draw),presentations=draw.size,
         seen_windows=len(np.unique(draw)),new_native_denoises=0)


def run(seed,budget,smoke):
    folder = HERE/(f"smoke_{seed}" if smoke else f"fits_{seed}_{budget}")
    folder.mkdir(exist_ok=True)
    stages = () if smoke else tuple(s for s in STAGES if s<=budget)
    (source,values),held,ledger,identity = load_groups(with_shear=not smoke)
    anchor = ledger["anchor"]
    fit_pack = package(source,{k:v for k,v in values.items() if k!="y"},anchor)
    target = values["y"].cuda()
    scale = target.new_tensor([ledger["fixed_risk"][d] for d in source.domain])
    draws = order(source,8 if smoke else budget,seed)
    assert all(len(set(one))==8 for one in draws)
    pd.DataFrame(draws).stack().reset_index(name="source_index").to_csv(folder/"draws.csv.gz",index=False,compression=GZIP)
    spec = folder/"definition.json"
    write(spec,dict(code={p:digest(HERE/p) for p in ("PROTOCOL.md","dynamic_corrector.py","fit_dynamic.py")},
                    data=identity,coverage=digest(COVERAGE/"receipt.json"),receiver=digest(RECEIVER_PATH/"receipt.json"),
                    receiver_checkpoint=digest(RECEIVER_PATH/"step480.pt"),arms=ARMS,stages=stages,seed=seed))
    stamps = {}
    for arm in ARMS:
        fit(folder/arm,arm,fit_pack,target,scale,draws,stages,digest(spec),seed)
        stamps[arm] = digest(folder/arm/"receipt.json")
        print(f"{arm}: {len(draws)} full-window updates",flush=True)
    if stages:
        forecasts = []
        for rows,fields in held:
            legal = {k:v for k,v in fields.items() if k!="y"}
            pack = package(rows,legal,anchor)
            truth,b = fields["y"],pack.base.cpu()
            odd,_ = replay_model(PARITY,parity_pack(rows,legal,anchor),"odd_aligned",480)
            fixed = {**{k:fields[k] for k in REFERENCES},"frozen_point":fields[anchor],
                     "frozen_receiver":b,"previous_odd":odd}
            for arm,p in fixed.items():
                output_rows(forecasts,rows,arm,0,seed,p,truth,b)
            for arm in ARMS:
                for stage in stages:
                    path = folder/arm/f"step{stage}.pt"
                    trusted(folder/arm,path.name)
                    p = forecast(restore(path,pack),pack,arm)
                    torch.testing.assert_close(p.mean(2),b.mean(2),atol=2e-7,rtol=3e-6)
                    output_rows(forecasts,rows,arm,stage,seed,p,truth,b)
        raw = pd.DataFrame(forecasts)
        raw.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(folder,definition=digest(spec),fits=stamps,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    options = argparse.ArgumentParser(description=__doc__)
    options.add_argument("--seed",type=int,choices=(42,7,109),default=SEED)
    options.add_argument("--budget",type=int,choices=STAGES,default=STAGES[-1])
    options.add_argument("--smoke",action="store_true")
    args = options.parse_args()
    setup()
    run(args.seed,args.budget,args.smoke)
