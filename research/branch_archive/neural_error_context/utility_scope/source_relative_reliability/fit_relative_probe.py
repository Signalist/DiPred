"""Fit matched, legal scalar selectors and score a frozen pair of issued forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from analyze_alignment import render
from build_relative_source import HERE, OUT as SOURCE, SEED
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from fit_shear_transfer import banks
from kinematics_data import digest
from score_phase import pairs

OUT = HERE/"probe"
ARMS = ("signed","motion","amplitude")
METRICS = ("mse","mean_field","dynamic","first","early5","late5")
LABELS = {"native":"Native-aware endpoint","history":"Zero-Native endpoint","half_mix":"Equal mix",
          "source_constant":"Source-fitted constant","signed":"Signed selector","motion":"Motion selector",
          "amplitude":"Amplitude selector"}
STEPS = 360


def attach_amplitude():
    _,rows,source,held,_,_,identity = banks()
    amp = []
    for r,values in [(rows,source),*held]:
        scale = values["x"].square().mean((1,2,3,4)).sqrt().clamp_min(1e-7)
        e = (values["error"].square().mean((1,3,4)).sqrt()/scale[:,None]).log1p().numpy()
        amp.append(r[["input_sha256"]].assign(**{f"amplitude_{j}":e[:,j] for j in range(4)}))
    q = pd.concat(amp,ignore_index=True)
    assert q.input_sha256.is_unique
    return q,identity


def read():
    labels = ("energy","alignment","basis_error","mean_energy","mean_alignment","mean_basis_error")
    amp,identity = attach_amplitude()
    sources = []
    for f in ("source_oof.csv.gz","development.csv.gz"):
        rec = trusted(SOURCE,f)
        raw = pd.read_csv(SOURCE/f,low_memory=False).merge(amp,on="input_sha256",how="left",validate="many_to_one")
        assert np.isfinite(raw.select_dtypes(include="number").filter(regex=r'^shared_|^signed_|^motion_|^amplitude_|^scale$')).all().all()
        agg = raw.sort_values("lead").drop_duplicates("input_sha256").set_index("input_sha256").drop(columns=["lead",*labels])
        decoded = raw.groupby("input_sha256")[list(labels)].mean()
        sources.append((raw,agg.join(decoded,validate="one_to_one")))
    return sources,identity,rec


def sample_weights(rows):
    n = rows.groupby(["domain","file"]).file.transform("size")
    files = rows.groupby("domain").file.transform("nunique")
    w = 1/(n.to_numpy()*files.to_numpy()*rows.scale.to_numpy())
    return torch.as_tensor(w/w.sum(),dtype=torch.float32)


def train(train,held,kind):
    keys = sorted(k for k in train.columns if k.startswith(("shared_",kind+"_")))
    assert len(keys)==11
    p,q = (b[keys].to_numpy(dtype=np.float32) for b in (train,held))
    center,scale = p.mean(0),p.std(0).clip(min=1e-6)
    x,z = (torch.tensor(np.tanh((a-center)/scale)) for a in (p,q))
    w = sample_weights(train)
    energy,alignment,basis = (torch.as_tensor(train[k].to_numpy(),dtype=torch.float32) for k in ("energy","alignment","basis_error"))
    denom = (basis*w).sum().clamp_min(1e-12)
    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(len(keys),16),nn.SiLU(),nn.Linear(16,1),nn.Sigmoid())
    nn.init.zeros_(net[-2].weight)
    nn.init.zeros_(net[-2].bias)
    opt = torch.optim.AdamW(net.parameters(),lr=.007,weight_decay=.006)
    trace = []
    for step in range(1,STEPS+1):
        coeff = net(x).squeeze(1)
        loss = ((basis-2*coeff*alignment+coeff.square()*energy)*w).sum()/denom
        opt.zero_grad(set_to_none=True)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        trace.append(dict(step=step,objective=loss.item(),gradient=norm.item(),weight_mean=coeff.detach().mean().item()))
    log = pd.DataFrame(trace)
    assert np.isfinite(log.to_numpy()).all()
    assert log.gradient.iloc[0]>0 and abs(log.weight_mean.iloc[0]-.5)<1e-7
    log.to_csv(OUT/f"{kind}_train.csv",index=False)
    path = OUT/f"{kind}.pt"
    torch.save(dict(weights=net.state_dict(),input_features=keys,center=torch.tensor(center),scale=torch.tensor(scale)),path)
    with torch.no_grad():
        answer = net(z).squeeze(1).numpy()
    return answer,sum(p.numel() for p in net.parameters())


def evaluate(raw,table,output):
    arr = []
    for name,v in output.items():
        c = pd.Series(v,index=table.index)
        z = raw.assign(weight=c.loc[raw.input_sha256].to_numpy())
        t = z.weight.to_numpy()
        risk = z.basis_error-2*t*z.alignment+t*t*z.energy
        mean = z.mean_basis_error-2*t*z.mean_alignment+t*t*z.mean_energy
        arr.append(z[["domain","panel","file","member","origin","rate","input_sha256","lead","weight"]].assign(
            arm=name,mse=risk,mean_field=mean,dynamic=risk-mean))
    lead = pd.concat(arr,ignore_index=True)
    assert lead.mse.min()>=-1e-10,lead.mse.min()
    lead.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    keys = ["domain","panel","arm","file","input_sha256"]
    window = lead.groupby(keys)[list(METRICS[:3])].mean()
    for n,idx in (("first",lead.lead.eq(1)),("early5",lead.lead.le(5)),("late5",lead.lead.ge(16))):
        window[n] = lead[idx].groupby(keys).mse.mean()
    window.reset_index().to_csv(OUT/"windows.csv.gz",index=False,compression=GZIP)
    files = window.groupby(level=keys[:-1]).mean()
    rng = np.random.default_rng(947077)
    result = []
    for (domain,panel),part in files.groupby(level=["domain","panel"]):
        sub = part.droplevel(["domain","panel"])
        for name in ARMS:
            a = sub.xs(name,level="arm")
            for ref in LABELS:
                if ref==name:
                    continue
                b = sub.xs(ref,level="arm")
                for metric in METRICS:
                    if (res:=pairs(a,b,metric,rng)):
                        result.append(dict(domain=domain,panel=panel,arm=name,reference=ref,metric=metric,**res))
    report = pd.DataFrame(result)
    report.to_csv(OUT/"paired.csv",index=False)
    g = ["domain","panel","arm","lead"]
    curves = lead.groupby([*g,"file"]).mse.mean().groupby(level=g).mean()
    curves.rename("mse").reset_index().to_csv(OUT/"curves.csv",index=False)
    display = {**LABELS,"native_dipred":"Native DiPred"}
    baseline = pd.read_csv(HERE.parent/"rayleigh_member_extension"/"fits_42"/"references.csv.gz",low_memory=False).query('arm=="native"')
    baseline = baseline.assign(arm="native_dipred").groupby([*g,"file"]).mse.mean().groupby(level=g).mean()
    everything = pd.concat((curves,baseline))
    for (d,panel),part in everything.groupby(level=g[:2]):
        z = part.droplevel(g[:2]).unstack("arm").rename(columns={"native":"native_endpoint","native_dipred":"native"})
        labels = {key:val for key,val in display.items() if key not in ("native","native_dipred")}
        labels.update(native_endpoint=LABELS["native"],native=display["native_dipred"])
        assert z.index.tolist()==list(range(1,21))
        render(z,labels,OUT/f"{d}_{panel}")
    print(report.query('arm=="signed" and metric=="mse" and domain!="source"')[
        ["domain","panel","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


def run():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    result,identity,_ = read()
    (_,train_data),(raw_held,held_data) = result
    n = len(held_data)
    w = sample_weights(train_data).numpy()
    constant = np.clip((w*train_data.alignment).sum()/(w*train_data.energy).sum(),0,1)
    output = dict(native=np.ones(n),history=np.zeros(n),half_mix=np.full(n,.5),source_constant=np.full(n,constant))
    sizes = {}
    for name in ARMS:
        output[name],sizes[name] = train(train_data,held_data,name)
    assert len(set(sizes.values()))==1
    evaluate(raw_held,held_data,output)
    save(OUT,source=digest(SOURCE/"receipt.json"),data=identity,code=digest(Path(__file__)),seed=SEED,steps=STEPS,
         parameters=sizes,source_constant=float(constant),new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    run()
