"""Train four matched auxiliaries with original-file exposure controlled exactly."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from episode_data import Support
from fit_material import banks, set_device
from kinematics_data import digest
from measured_attention import ID, choose
from prefix_aux import PREFIXES, PrefixForecaster

HERE = Path(__file__).resolve().parent
OUT = HERE / "auxiliary"
SEED = 42
STEPS = (180, 360)


def training_roles(meta):
    unique = sorted(meta.file.unique(), key=lambda f: hashlib.sha256(f"support-fold-v1:{f}".encode()).digest())
    assert len(unique) == 31
    return [unique[i:i+7] for i in range(0, 28, 7)], unique[28:]


def sources():
    pack, meta, registered = banks()
    train, train_meta = choose(pack, meta, "fit")
    validate, validate_meta = choose(pack, meta, "development")
    assert set(train_meta.file).isdisjoint(validate_meta.file)
    return train, train_meta, validate, validate_meta, registered


def fit_model(fold, clips, meta, files, scale):
    torch.manual_seed(SEED)
    model = PrefixForecaster().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.0005)
    by_file = {f: meta.index[meta.file.eq(f)].to_numpy() for f in files}
    chooser = np.random.default_rng(SEED+fold*19)
    length_order = np.resize(np.array(PREFIXES, dtype=np.int64), STEPS[-1])
    np.random.default_rng(SEED+917).shuffle(length_order)
    weights, records = {}, []
    order = hashlib.sha256()
    for step, length in enumerate(length_order, 1):
        files_here = chooser.choice(files, 12, replace=False)
        batch = np.array([chooser.choice(by_file[f]) for f in files_here], dtype=np.int64)
        order.update(batch.tobytes())
        x, y = clips[batch, :, :length], clips[batch, :, length:length+20]
        forecast = model(x)
        if step==1:
            assert torch.equal(forecast, x[:, :, -1:].expand_as(y))
        error = (forecast-y).square().mean((0, 1, 3, 4))
        loss = error.mean()/scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        total = torch.nn.utils.clip_grad_norm_(model.parameters(), 3.)
        internal = model.encode.weight.grad.norm()
        if step==3:
            assert internal>0
        opt.step()
        record = (step, int(length), *torch.stack((loss, error.mean(), error[:4].mean(), error[-4:].mean(), total, internal)).detach().cpu().tolist())
        assert np.isfinite(record).all()
        records.append(record)
        if step in STEPS:
            path=OUT/f"fold{fold}_{step}.pt"
            torch.save(model.state_dict(), path)
            weights[str(step)] = digest(path)
            print("auxiliary", fold, step, "physical train MSE", record[3], flush=True)
    columns=("step", "observed_frames", "loss", "mse", "first4", "last4", "grad", "encoder_grad")
    pd.DataFrame(records, columns=columns).to_csv(OUT/f"fold{fold}_training.csv", index=False)
    return dict(files=sorted(files), weights=weights, parameters=sum(p.numel() for p in model.parameters()),
                schedule=order.hexdigest(), sample_presentations=12*STEPS[-1], step3_encoder_grad=records[2][-1])


def load(fold, info, step=STEPS[-1]):
    file=OUT/f"fold{fold}_{step}.pt"
    assert digest(file)==info["weights"][str(step)]
    net=PrefixForecaster().cuda().eval()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net


@torch.inference_mode()
def assess(held, meta, model_info):
    plain = Support().ff
    clips = torch.cat((held["x"], held["y"]), dim=2)
    results=[]
    nets={f"fold{j}":load(j,info) for j,info in enumerate(model_info)}
    for length in PREFIXES:
        x, y = clips[:, :, :length], clips[:, :, length:length+20]
        pre=dict(fforma=plain(x), persistence=x[:, :, -1:].expand_as(y))
        for key, model in nets.items():
            pre[key] = model(x)
        for arm, forecast in pre.items():
            err=(forecast-y).square().mean((1, 3, 4)).cpu().numpy()
            for lead, error in enumerate(err.T,1):
                results.append(meta[list(ID)].assign(prefix=length, lead=lead, arm=arm, mse=error,
                                                      within_observed=length+lead<=20))
    physical=pd.concat(results,ignore_index=True)
    assert len(physical)==len(meta)*len(PREFIXES)*len(pre)*20
    physical.to_csv(OUT/"held_leads.csv.gz", index=False)
    first=physical[physical.lead.le(4)].groupby(["prefix","arm","file"]).mse.mean()
    first.groupby(level=["prefix","arm"]).mean().to_csv(OUT/"held_first4_risk.csv")
    return len(physical)


def main():
    set_device()
    OUT.mkdir(exist_ok=True)
    train, index, validate, dev, registered=sources()
    folds, omitted=training_roles(index)
    wav=torch.cat((train["x"], train["y"]), dim=2)
    observed=torch.tensor(index.file.isin(set(sum(folds, []))).to_numpy(), device="cuda")
    scale=float((wav[observed, :, 19:20]-wav[observed, :, 20:]).square().mean())
    fits=[]
    for fold, held in enumerate(folds):
        add=sorted(set(sum(folds, []))-set(held))
        assert len(add)==21 and set(add).isdisjoint(dev.file)
        fits.append(fit_model(fold,wav,index,add,scale))
    rows=assess(validate,dev,fits)
    lock=dict(code=digest(Path(__file__)), auxiliary_code=digest(HERE/"prefix_aux.py"), registered=registered,
              folds=folds, unused_train_files=omitted, models=fits, physical_training_scale=scale, snapshots=STEPS,
              frozen_development_fold=0, future_supervision="real physical velocity", matches_distillation_labels=False,
              held_rows=rows, native_calls=0, independent_confirmation_opened=0)
    (OUT/"receipt.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("Verified four independent file-held auxiliary fits and",rows,"held physical scores",flush=True)


if __name__=="__main__":
    main()
