"""Compare ordered, reversed, current-frame and strict-history dynamic residuals."""
import argparse

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from crossfit_anchor import FOLDER, REFERENCE, ROOT, locked_source, read_anchor
from fit_coordinate import STEPS
from fit_signed_state import inputs, readouts
from local_frame_attention import ARMS, FrameAttention, encode
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import COMMON_SCALE
from train_prefix import configure


DEST = ROOT/"fit"
ANCHOR = "history_crossfit_deployed"


def legal_fields(panel, ids, frozen, proxy, arm):
    return encode(panel["x"][ids],frozen,panel["refs"]["native"][ids],proxy,
                  panel["support"][ids],panel["rate"][ids],arm)


def training_fields(old, new, plan, upstream, arm):
    a,b = plan["fit_old"],plan["fit_new"]
    c = plan["cross"].cuda()
    lower = legal_fields(old,a,c[:len(a)],old["refs"]["strict_full"][a],arm)
    upper = legal_fields(new,b,c[len(a):],upstream["fields"][:,2].cuda(),arm)
    return c,tuple(torch.cat((x,y)) for x,y in zip(lower,upper)),torch.cat((old["y"][a],new["y"][b]))


def train(model, bank, order, arm, folder, binding):
    folder.mkdir(exist_ok=True,parents=True)
    p = folder/"receipt.json"
    if p.exists():
        proof = read_json(p)
        assert proof["definition"]==binding and read_json(folder/"order.json")==order
        assert all(sha_file(folder/k)==v for k,v in proof["products"].items())
        return
    c,features,y = bank
    opt = torch.optim.AdamW(model.parameters(),lr=.0008,weight_decay=.001)
    log = []
    for step,ids in enumerate(order,1):
        d,state = model(*(v[ids] for v in features),arm)
        err = ((c[ids]+d-y[ids])/COMMON_SCALE).square()
        assert d.mean(2).abs().max().item()<1e-7
        if step==1:
            assert not d.count_nonzero().item()
        opt.zero_grad(set_to_none=True)
        err.mean().backward()
        g = torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        query,key,value = (layer.weight.grad.norm() for layer in (model.query,model.key,model.value))
        tag_value = model.value_position.grad.norm()
        if step==2:
            assert min(query.item(),key.item(),tag_value.item())>0
        opt.step()
        row = (err.mean(),err[:,:,:1].mean(),err[:,:,:5].mean(),err[:,:,-5:].mean(),g,query,key,value,tag_value,
               d.square().mean(),state.var())
        log.append([step,*torch.stack(row).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(),folder/f"step{step}.pt")
    assert np.isfinite(log).all()
    cols = ["step","mse","first","early5","late5","grad_norm","query_gradient","key_gradient","value_gradient",
            "value_lag_gradient","correction_energy","relation_variance"]
    pd.DataFrame(log,columns=cols).to_csv(folder/"train.csv",index=False)
    write(folder/"order.json",order)
    write(p,dict(definition=binding,parameters=sum(v.numel() for v in model.parameters()),updates=len(order),
                 products={f.name:sha_file(f) for f in folder.iterdir() if f!=p}))


def load_weights(folder, step):
    f = folder/f"step{step}.pt"
    assert sha_file(f)==read_json(folder/"receipt.json")["products"][f.name]
    net = FrameAttention().cuda().eval().requires_grad_(False)
    net.load_state_dict(torch.load(f,map_location="cuda",weights_only=True))
    return net


@torch.no_grad()
def forecast(model, legal, picks, anchor, arm):
    forecasted = []
    for i in range(0,len(picks),8):
        ids = picks[i:i+8]
        base = anchor[i:i+len(ids)].cuda()
        q = legal_fields(legal,ids,base,legal["refs"]["strict_full"][ids],arm)
        d,_ = model(*q,arm)
        assert d.mean(2).abs().max().item()<1e-7
        forecasted.append(d.cpu())
    return torch.cat(forecasted)


def run(seed):
    configure()
    torch.set_num_threads(4)
    data, folds, more, issued, reference, provenance = locked_source()
    anchors, receipt = read_anchor()
    out = DEST/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    registered = out/"definition.json"
    spec = dict(code=sha_file(__file__),model=sha_file(ROOT/"local_frame_attention.py"),seed=seed,arms=list(ARMS),
                anchor=sha_file(FOLDER/"receipt.json"),source=provenance,steps=list(STEPS))
    if registered.exists():
        assert spec==read_json(registered)
    else:
        write(registered,spec)
    stamp = sha_file(registered)
    old = data["old"]
    raw, terms, fitted = [],[],{}
    for fold,(fit_ids,held,_,_) in folds.items():
        p = anchors[str(fold)]
        sample = issued[str(fold)]
        assert p["fit_old"]==fit_ids and p["held_old"]==held and p["fit_new"]==sample["indices"]
        control = REFERENCE/str(fold)/"added"/"zero_native"
        proof = control/"receipt.json"
        assert sha_file(proof)==reference["fits"][f"{fold}/added/zero_native"]
        assert sha_file(control/"order.json")==read_json(proof)["products"]["order.json"]
        order = read_json(control/"order.json")
        trial = [("old",old,held)]
        if fold==0:
            extra = data["expanded"]
            trial.append(("expanded",extra,list(range(len(extra["x"])))))
        test = []
        for tag,panel,ids in trial:
            x = inputs(panel,ids)
            c = p["evaluation"][tag]
            raw.extend(readouts(x,c,ANCHOR,0,seed,tag,fold))
            legal = {k:panel[k] for k in ("x","refs","support","rate")}
            test.append((tag,legal,ids,x,c))
        for arm in ARMS:
            variables = training_fields(old,more,p,sample,arm)
            folder = out/str(fold)/arm
            torch.manual_seed(seed)
            net = FrameAttention().cuda()
            train(net,variables,order,arm,folder,stamp)
            fitted[f"{fold}/{arm}"] = sha_file(folder/"receipt.json")
            for step in STEPS:
                model = load_weights(folder,step)
                for tag,legal,ids,meta,c in test:
                    d = forecast(model,legal,ids,c,arm)
                    raw.extend(readouts(meta,c+d,arm,step,seed,tag,fold))
                    e = meta.target-c
                    relative = torch.stack(tuple(t.mean((1,3,4)) for t in (e.square(),2*e*d,d.square())),dim=-1)
                    for r,evidence in zip(meta.rows,relative.tolist()):
                        terms.extend(dict(panel=tag,fold=fold,file=r["file"],group=r["group"],boundary=r["boundary"],
                            rate=r["rate"],checkpoint=step,seed=seed,arm=arm,lead=i,anchor_mse=v[0],twice_dot=v[1],energy=v[2])
                            for i,v in enumerate(evidence,1))
            print(seed,fold,arm,"trained and evaluated",flush=True)
    table = pd.DataFrame(raw)
    window = ["panel","file","rate","boundary","arm","seed","checkpoint"]
    assert not table.duplicated(window+["lead"]).any() and table.groupby(window).lead.nunique().eq(20).all()
    table.assign(first=table.mse.where(table.lead.eq(1)),early5=table.mse.where(table.lead.le(5)),late5=table.mse.where(table.lead.ge(16))
                 ).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(terms).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    write(out/"receipt.json",dict(definition=stamp,fits=fitted,anchor_tensor=receipt["tensor"],updates=len(fitted)*STEPS[-1],
          new_native_denoises=0,new_confirmation_opened=0,
          products={n:sha_file(out/n) for n in ("physical_leads.csv.gz","signed_leads.csv.gz")}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    run(parser.parse_args().seed)
