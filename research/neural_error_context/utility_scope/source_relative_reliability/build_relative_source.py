"""Issue true original-file cross-fitted endpoints and additive physical score terms."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from context_data import MOTION, SIGNED
from fit_dynamic import setup
from fit_phase import GZIP, save, training, trusted
from fit_regime_coverage import load_source_model
from fit_shear_transfer import HISTORY, OUT as SHEAR, banks, features
from kinematics_data import digest
from phase_corrector import predict

HERE = Path(__file__).resolve().parent
OUT = HERE/"source"
SEED = 42
FOLDS = 3
STEP = 480
ENDPOINTS = (HISTORY,SIGNED)
COLS = ["domain","panel","phase","role","file","member","origin","rate","input_sha256","target_sha256"]


def fold_files(rows):
    file_fold = {}
    for _,scope in rows.groupby("domain"):
        names = sorted(scope.file.unique(),key=lambda k:sha256(f"relative-source-v1:{k}".encode()).digest())
        file_fold.update({k:i%FOLDS for i,k in enumerate(names)})
    return rows.file.map(file_fold).to_numpy()


def fold_draws(rows,reference,fold,held):
    pool = rows.loc[fold!=held]
    rng = np.random.default_rng(917264+held)
    matched = {k:{n:v.index.to_numpy() for n,v in g.groupby("file")} for k,g in pool.groupby(["domain","panel","rate"])}
    domain,panel,rate,file,origin = [rows[k].to_numpy() for k in ("domain","panel","rate","file","origin")]
    drawn = reference.copy()
    for i,previous in enumerate(reference):
        hold = fold[previous]==held
        used = set(file[previous[~hold]])
        for j in np.flatnonzero(hold):
            ix = previous[j]
            options = matched[domain[ix],panel[ix],rate[ix]]
            allowed = [f for f in options if f not in used]
            assert allowed,(held,domain[ix],panel[ix],rate[ix],used)
            best = {f:np.abs(origin[options[f]]-origin[ix]).min() for f in allowed}
            nearest = min(best.values())
            choices = [f for f in allowed if best[f]==nearest]
            name = rng.choice(choices)
            subset = options[name]
            drawn[i,j] = rng.choice(subset[np.abs(origin[subset]-origin[ix])==nearest])
            used.add(name)
    assert not (fold[drawn]==held).any() and np.array_equal(drawn[fold[reference]!=held],reference[fold[reference]!=held])
    assert all(len(set(file[i]))==8 for i in drawn)
    for k in (domain,panel,rate):
        assert np.array_equal(k[drawn],k[reference])
    return drawn


def summary(a):
    return a.mean((1,2,3,4))


def rms(a):
    return summary(a.square()).clamp_min(1e-20).sqrt()


def angle(a,b):
    return summary(a*b)/(rms(a)*rms(b)).clamp_min(1e-12)


@torch.inference_mode()
def encode(observed,pack,native,history):
    x = observed.cuda()
    diff = native-history
    unit = rms(x).clamp_min(1e-7)
    motion = x.diff(dim=2)
    vals = dict(shared_unit=unit.log(),shared_late_motion=(rms(motion[:,:,-5:])/unit).log1p(),
                shared_early_motion=(rms(motion[:,:,:5])/unit).log1p(),shared_disagreement=(rms(diff)/unit).log1p(),
                shared_readout_mean=(rms(diff.mean(2,keepdim=True))/unit).log1p(),
                shared_history_variation=(rms(history-history.mean(2,keepdim=True))/unit).log1p(),
                shared_innovation_angle=angle(diff.mean(2,keepdim=True),motion[:,:,-4:].mean(2,keepdim=True)))
    pooled = torch.nn.functional.avg_pool3d(diff,(1,4,4))
    for arm,k in ((SIGNED,"signed"),(MOTION,"motion")):
        e = pack.support[arm].sinh()*pack.scale
        vals[f"{k}_level_coherence"] = rms(e.mean(2,keepdim=True))/rms(e)
        vals[f"{k}_continued_direction"] = angle(e[:,:,1:],e[:,:,:-1])
        vals[f"{k}_initial_disagreement"] = angle(e,pooled[:,:,:4])
        vals[f"{k}_terminal_disagreement"] = angle(e,pooled[:,:,-4:])
    return {key:value.detach().cpu().numpy() for key,value in vals.items()}


@torch.inference_mode()
def predict_pair(rows,values,anchor,weights,endpoints):
    result = {}
    packs = {}
    for name in ENDPOINTS:
        pack,arm = features(name,values,rows,anchor)
        packs[name] = pack
        net = load_source_model(endpoints/name,pack.shared.shape[1],STEP)
        result[name] = predict(net,pack,arm)
    h,v = (result[k] for k in ENDPOINTS)
    meta = rows[COLS].copy()
    meta["scale"] = rows.domain.map(weights)
    meta = meta.assign(**encode(values["x"],packs[SIGNED],v,h))
    d = v-h
    e = values["y"].cuda()-h
    cores = dict(energy=d.square(),alignment=e*d,basis_error=e.square())
    mean_d,mean_e = d.mean(2,keepdim=True),e.mean(2,keepdim=True)
    cores.update(mean_energy=mean_d.square().expand_as(d),mean_alignment=(mean_e*mean_d).expand_as(d),
                 mean_basis_error=mean_e.square().expand_as(d))
    terms = {k:a.mean((1,3,4)).cpu().numpy() for k,a in cores.items()}
    out = [meta.assign(lead=i+1,**{name:z[:,i] for name,z in terms.items()}) for i in range(20)]
    return pd.concat(out,ignore_index=True)


def process():
    _,src,bank,held,anchor,weights,identity = banks()
    origin = SHEAR/str(SEED)
    trusted(origin,"draws.csv.gz")
    draw = pd.read_csv(origin/"draws.csv.gz").source_index.to_numpy().reshape(STEP,8)
    fold = fold_files(src)
    assert src.input_sha256.is_unique and src.target_sha256.is_unique
    src[COLS].assign(fold=fold,source_index=np.arange(len(src))).to_csv(OUT/"folds.csv.gz",index=False,compression=GZIP)
    spec = OUT/"definition.json"
    template = dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),fixed=digest(origin/"receipt.json"),
                    data=identity,anchor=anchor,scales=weights,folds=digest(OUT/"folds.csv.gz"),seed=SEED)
    write(spec,template)
    features_fit = {k:features(k,bank,src,anchor) for k in ENDPOINTS}
    y = bank["y"].cuda()
    scale = y.new_tensor(src.domain.map(weights).to_numpy())
    fit,schedules,receipts = [],[],{}
    for j in range(FOLDS):
        root = OUT/str(j)
        root.mkdir(exist_ok=True)
        held_idx = np.flatnonzero(fold==j)
        b = fold_draws(src,draw,fold,j)
        schedules.append(pd.DataFrame(dict(fold=j,step=np.repeat(np.arange(1,STEP+1),8),slot=np.tile(np.arange(8),STEP),
            original=draw.flatten(),case=b.flatten(),exact_origin=src.origin.to_numpy()[draw.flatten()]==src.origin.to_numpy()[b.flatten()])))
        spec_fold = root/"definition.json"
        write(spec_fold,dict(design=digest(spec),fold=j,draw=sha256(b.tobytes()).hexdigest()))
        for name,(pack,arm) in features_fit.items():
            training(root/name,pack,y,scale,b,arm,SEED,digest(spec_fold),(STEP,))
            receipts[f"{j}/{name}"] = digest(root/name/"receipt.json")
            print(j,name,STEP,flush=True)
        rows = src.iloc[held_idx].reset_index(drop=True)
        a = predict_pair(rows,{k:v[held_idx] for k,v in bank.items()},anchor,weights,root)
        fit.append(a.assign(fold=j))
    all_draws = pd.concat(schedules,ignore_index=True)
    all_draws.to_csv(OUT/"draws.csv.gz",index=False,compression=GZIP)
    train = pd.concat(fit,ignore_index=True)
    assert train.groupby("input_sha256").lead.nunique().eq(20).all() and train.input_sha256.nunique()==len(src)
    train.to_csv(OUT/"source_oof.csv.gz",index=False,compression=GZIP)
    future = pd.concat([predict_pair(r,b,anchor,weights,origin) for r,b in held],ignore_index=True)
    assert set(future.input_sha256).isdisjoint(train.input_sha256)
    future.to_csv(OUT/"development.csv.gz",index=False,compression=GZIP)
    save(OUT,definition=digest(spec),fits=receipts,updates=STEP*len(ENDPOINTS)*FOLDS,upstream_stack_frozen=True,
         new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    setup()
    OUT.mkdir(exist_ok=True)
    process()
