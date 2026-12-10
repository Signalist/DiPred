"""Test zero-time-mean corrections after retaining the learned strong mean."""

from phase_regime_data import ROOT, load

from dataclasses import replace

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from fit_phase import GZIP, OUT as POINT, output_rows, package, points, save, trusted
from history_basis import native_defaults
from issue_phase import load_head
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from score_phase import pairs

OUT = ROOT/"freeze_mean"
ARMS = ("aligned","shifted_phase")
STEPS = 240


class DynamicHead(PhaseHead):
    def __init__(self,width):
        super().__init__(width)
        self.mean_head.requires_grad_(False)

    def forward(self,pack,index,arm):
        _,delta,state,attention = super().forward(pack,index,arm)
        positive = delta-delta.mean(2,keepdim=True)
        return pack.anchor[index]+positive,positive,state,attention


def fit(folder,source,truth,weights,schedule,arm,stamp):
    torch.manual_seed(42)
    model = DynamicHead(source.shared.shape[1]).cuda()
    if (folder/"receipt.json").is_file():
        trusted(folder,"step240.pt")
        assert trusted(folder,"train.csv")["definition"]==stamp
        model.load_state_dict(torch.load(folder/"step240.pt",map_location="cpu",weights_only=True))
        return model.eval()
    folder.mkdir(parents=True,exist_ok=True)
    op = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=.0008,weight_decay=.001)
    data = []
    for step,slots in enumerate(schedule,1):
        ids = torch.as_tensor(slots,device=truth.device)
        p,d,state,_ = model(source,ids,arm)
        e = p-truth[ids]
        window = e.square().mean((1,2,3,4))
        loss = (window/weights[ids]).mean()
        op.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(),.8)
        head = model.dynamic_head.weight.grad.norm()
        feature = model.fields[0].weight.grad.norm()
        if step==1:
            assert torch.equal(p,source.anchor[ids]) and head>0
        if step==2:
            assert feature>0
        op.step()
        values = (loss,window.mean(),d.square().mean(),d.mean(2).abs().max(),state.var(unbiased=False),grad,head,feature)
        data.append([step,*torch.stack(values).detach().cpu().tolist()])
    cols = ("step","objective","mse","delta_power","mean_drift","state_variance","gradient","head_grad","feature_grad")
    log = pd.DataFrame(data,columns=cols)
    assert np.isfinite(log.to_numpy()).all() and log.mean_drift.max()<2e-7
    log.to_csv(folder/"train.csv",index=False)
    torch.save(model.state_dict(),folder/"step240.pt")
    save(folder,definition=stamp,seed=42,updates=len(schedule),new_native_denoises=0,
         parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    return model.eval()


def score(windows,out):
    rows = []
    rng = np.random.default_rng(763)
    keys = ("domain","panel","rate")
    for tag,d in windows.groupby(list(keys)):
        fields = {a:g.groupby("file")[["mse","dynamic","lag1","lag4","first","early5","late5","mean_field"]].mean()
                  for a,g in d.groupby("arm")}
        for a,b in (("aligned","frozen_mean"),("shifted_phase","frozen_mean"),("aligned","shifted_phase"),
                    ("aligned","original_full"),("aligned","frozen_point"),("frozen_mean","frozen_point")):
            assert set(fields[a].index)==set(fields[b].index)
            for metric in fields[a].columns:
                results = pairs(fields[a],fields[b],metric,rng)
                if results:
                    rows.append(dict(zip(keys,tag),arm=a,reference=b,metric=metric,**results))
    result = pd.DataFrame(rows)
    result.to_csv(out/"paired.csv",index=False)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    primary = POINT/"42"
    book = trusted(COVERAGE,"roster.csv.gz")
    rows,f,_,ids = load()
    train_idx,held_idx = (np.flatnonzero(rows.phase.eq(k)) for k in ("fit","development"))
    tr,va = (rows.iloc[i].reset_index(drop=True) for i in (train_idx,held_idx))
    a,b = ({k:v[i] for k,v in f.items()} for i in (train_idx,held_idx))
    strong,sample = (package(m,r,book["anchor"]) for m,r in ((a,tr),(b,va)))
    y = a["y"].cuda()
    scales = y.new_tensor([book["fixed_risk"][d] for d in tr.domain])
    draws = pd.read_csv(primary/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)[:STEPS]
    p = primary/"aligned"/"step480.pt"
    old = load_head(p,strong)
    original = predict(old,sample,"aligned")
    train_mean = (predict(old,strong,"aligned")-strong.anchor).mean(2,keepdim=True)
    held_mean = (original-sample.anchor).mean(2,keepdim=True)
    fit_scope = replace(strong,anchor=strong.anchor+train_mean)
    held_scope = replace(sample,anchor=sample.anchor+held_mean)
    stamp = OUT/"definition.json"
    write(stamp,dict(code=digest(ROOT/"freeze_mean.py"),protocol=digest(ROOT/"DYNAMIC_FOLLOWUP.md"),data=ids,
                     frozen_mean_source=digest(p),source_fits=digest(primary/"receipt.json"),
                     reference=digest(COVERAGE/"receipt.json"),seed=42))
    rows = []
    for arm,answer in (("frozen_point",sample.anchor),("original_full",original),("frozen_mean",held_scope.anchor)):
        output_rows(rows,va,arm,0,42,answer.cpu(),b["y"],sample.anchor.cpu())
    for arm in ARMS:
        model = fit(OUT/arm,fit_scope,y,scales,draws,arm,digest(stamp))
        p = predict(model,held_scope,arm).cpu()
        output_rows(rows,va,arm,STEPS,42,p,b["y"],sample.anchor.cpu())
    raw = pd.DataFrame(rows)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    table = score(points(raw),OUT)
    save(OUT,definition=digest(stamp),fits={a:digest(OUT/a/"receipt.json") for a in ARMS},
         new_native_denoises=0,new_confirmation_opened=0)
    print(table.query('metric in ("mse","dynamic")')[
        ["domain","panel","arm","reference","metric","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
