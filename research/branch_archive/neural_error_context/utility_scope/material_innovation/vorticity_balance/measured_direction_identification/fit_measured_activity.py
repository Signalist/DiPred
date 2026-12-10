"""Train matched corrections in observed-activity coordinates and score physical errors."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_direct_oof import data_source, fold_data
from fit_measured_scope import OUT as BASE, STEPS, with_columns
from fit_signed_state import inputs, readouts, schedule
from local_context_operator import LocalContextOperator, SCALE
from measured_activity import MODES, activity, adapt, predict, reference
from physical_scores import fit_scores
from run_innovations import read_json
from score_components import checked
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"activity"
SEED = 42
ORIGINAL_TRAINER = "323dd611ede4431c5260775d11f7c56faaa0b48eee875e5887fccb09c5cc3982"
COMPARE = ("expanded_signed","expanded_motion","expanded_blank","measured_mean","native","simple_refit","ordinary_ridge")


def train(data, order, folder, stamp, seed=SEED):
    folder.mkdir(parents=True,exist_ok=True)
    receipt = folder/"receipt.json"
    if receipt.exists():
        existing = read_json(receipt)
        assert existing["definition"]==stamp and read_json(folder/"order.json")==order
        assert all(sha_file(folder/i)==v for i,v in existing["products"].items())
        return
    torch.manual_seed(seed)
    net = LocalContextOperator().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.0008,weight_decay=.001)
    trace = []
    for step, index in enumerate(order,1):
        change,state = net(*(z[index] for z in data["features"]),"solve_aligned")
        delta = change*data["physical_factor"][index]
        c = data["c"][index]
        if step==1:
            assert torch.equal(c+delta,c)
        v = ((c+delta-data["y"][index])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        v.mean().backward()
        g = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        encoder = net.encoder[0].weight.grad.norm()
        if step==2:
            assert encoder>0
        opt.step()
        trace.append((step,*torch.stack((v.mean(),v[:,:,0].mean(),v[:,:,:5].mean(),v[:,:,-5:].mean(),
                     delta.square().mean(),state.var(),g,encoder)).detach().cpu().tolist()))
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(trace).all()
    columns = ("step","mse","first","early5","late5","increment_energy","state_var","grad","encoder_grad")
    pd.DataFrame(trace,columns=columns).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(receipt,dict(definition=stamp,parameters=sum(x.numel() for x in net.parameters()),updates=len(trace),
          products={x.name:sha_file(x) for x in folder.iterdir() if x!=receipt}))


def restore(folder, step):
    weight = folder/f"step{step}.pt"
    assert sha_file(weight)==read_json(folder/"receipt.json")["products"][weight.name]
    net = LocalContextOperator().cuda().eval()
    net.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return net


def run():
    panels, groups, data = data_source()
    prev = BASE/str(SEED)
    checks = read_json(prev/"receipt.json")
    OUT.mkdir(exist_ok=True)
    manifest = OUT/"definition.json"
    import measured_activity
    binding = dict(code=sha_file(__file__),model=sha_file(measured_activity.__file__),
                   source=sha_file(prev/"receipt.json"), data=data, seed=SEED,
                   modes=list(MODES),steps=list(STEPS),protocol=sha_file(ROOT/"SCALES_PROTOCOL.md"))
    if not manifest.exists():
        write(manifest,binding)
    locked = read_json(manifest)
    if locked["code"]==ORIGINAL_TRAINER:
        binding["code"] = ORIGINAL_TRAINER
    assert locked==binding
    fitted, rows, factors, refs = {}, [], [], []
    for fold, group in enumerate(groups):
        train_data,panel,held,ids,scope = fold_data(panels,group,fold)
        centre = reference(train_data)
        refs.append(dict(fold=fold,fast=centre[0].item(),slow=centre[1].item()))
        for label,item in (("fit",train_data),("held",held)):
            r = torch.as_tensor(item["rows"].rate.to_numpy(),device=centre.device)
            a = activity(item)
            f = item["rows"].assign(fold=fold,scope=scope,split=label,activity=a.cpu().numpy(),
                    factor=(a/centre[r-1]).clamp(.25,4).cpu().numpy())
            factors.append(f[["fold","scope","split","file","boundary","rate","activity","factor"]])
        order = schedule(train_data,list(range(len(train_data["rows"]))),SEED+fold)
        original = prev/f"{fold}/expanded_signed"
        assert sha_file(original/"receipt.json")==checks["fits"][f"{fold}/expanded_signed"]
        assert read_json(original/"order.json")==order
        labels = inputs(panel,ids)
        for name in MODES:
            train_rates = torch.as_tensor(train_data["rows"].rate.to_numpy(),device=centre.device)
            eval_rates = torch.as_tensor(held["rows"].rate.to_numpy(),device=centre.device)
            fit = adapt(train_data,train_rates,centre,name)
            val = adapt(held,eval_rates,centre,name)
            dest = OUT/f"{fold}/{name}"
            train(fit,order,dest,sha_file(manifest))
            fitted[f"{fold}/{name}"] = sha_file(dest/"receipt.json")
            for step in STEPS:
                predicted = predict(restore(dest,step),val)
                rows.extend(dict(v,scope=scope) for v in readouts(labels,predicted,name,step,SEED,"measured",fold))
            print(fold,name,"physical activity test trained",flush=True)
    fresh = with_columns(pd.DataFrame(rows))
    frozen = checked(prev,"physical_leads.csv.gz")
    frozen = frozen[frozen.arm.isin(COMPARE)]
    candidates = pd.concat((fresh,frozen),ignore_index=True)
    pairs = [(a,b) for a in MODES for b in ("expanded_signed","expanded_motion","measured_mean")]
    pairs.extend((("scale_signed","scale_motion"),("scale_signed","input_only_signed")))
    paired = fit_scores(candidates,pairs,STEPS)
    products = {"physical_leads.csv.gz":fresh,"paired.csv":paired,
                "per_window_scales.csv":pd.concat(factors),"fit_activity.csv":pd.DataFrame(refs)}
    for f,p in products.items():
        p.to_csv(OUT/f,index=False,compression=GZIP if f.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(manifest),fits=fitted,updates=len(fitted)*STEPS[-1],
          new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(OUT/k) for k in products}))
    print(paired.query("view=='full'&rate==0&checkpoint==480&metric=='mse'")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
