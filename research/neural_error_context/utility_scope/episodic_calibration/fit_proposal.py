"""Cross-fit the original two-direction proposal without condition or file overlap."""
import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import torch

from fit_probe import FILE, GROUP, SampleWindows, retained
from fit_readout import LocalReadout, combine, outputs, rows, validate
from kinematics_data import digest
from readout_data import FIT, VALID, frozen_state, load_data
from score_directions import HERE as PRIOR
from support_data import HERE

SCOPES = ("all", "cylinder_low", "cylinder_high")
FOLDS = 4
CENTER = "strong_state"
STEPS = 1200
SEEDS = (42,7,109)


def group_folds(frame, allowed, design="blocked"):
    labels = np.full(len(frame), -1, dtype=np.int8)
    kept = frame.iloc[allowed]
    # All cases of a physical condition in each family stay together.
    for domain, g in kept.groupby("domain", sort=True):
        conditions = pd.to_numeric(g.group, errors="raise").to_numpy()
        unique = np.unique(conditions)
        assert len(unique) >= FOLDS, (domain, unique)
        parts = ([unique[n::FOLDS] for n in range(FOLDS)] if design=="interleaved"
                 and domain=="numerical_cylinder" else np.array_split(unique,FOLDS))
        for fold, block in enumerate(parts):
            labels[g.index[np.isin(conditions,block)].to_numpy()] = fold
    assert (labels[allowed] >= 0).all()
    split = kept.assign(inner_fold=labels[allowed]).groupby(["domain","file"]).inner_fold.nunique()
    assert (split == 1).all()
    return labels


def fit_fold(tr, tm, ids, seed, steps, destination, val=None):
    torch.manual_seed(seed)
    net = LocalReadout(tr["feat"].shape[-1]).cuda()
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.0005)
    weights = tm.iloc[ids].groupby(FILE).prior.mean().groupby(level=[0,1,2]).mean().to_dict()
    risk = torch.tensor([max(weights.get(k,1.),1e-10) for k in tm[GROUP].itertuples(index=False,name=None)],
                        device="cuda",dtype=torch.float32)
    sample = SampleWindows(tm,ids,seed)
    signature = hashlib.sha256()
    log = []
    best = float("inf")
    for n in range(steps+1):
        update = dict(step=n)
        if val is not None and n%150 == 0:
            va,vm,keep = val
            check = validate(net,va,vm,keep,1)
            update["selection"] = check
            if check < best:
                torch.save(net.state_dict(),destination)
                best,selected = check,n
        if n < steps:
            net.train()
            ids_batch = sample.draw()
            signature.update(ids_batch.tobytes())
            excess,amp = outputs(net,tr,ids_batch,1)
            loss = (excess/risk[ids_batch]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            assert torch.isfinite(grad), destination
            opt.step()
            update.update(physical_risk=float((tr["risk"][ids_batch]+excess).mean()),
                          loss=float(loss.detach().cpu()), gradient=float(grad),
                          amplitude_rms=float(amp.square().mean().sqrt()))
        log.append(update)
    if val is None:
        torch.save(net.state_dict(),destination)
        selected = steps
    else:
        net.load_state_dict(torch.load(destination,map_location="cpu"))
    pd.DataFrame(log).to_csv(destination.with_suffix(".csv"),index=False)
    return net.eval().requires_grad_(False), dict(fit=len(ids),steps=steps,selected=selected,
                                                 sampler=signature.hexdigest(),sha=digest(destination))


def as_model(path, width, upstream=True):
    w = torch.load(path,map_location="cpu")
    receipt = path.with_suffix(".json")
    if upstream:
        metadata = json.loads(receipt.read_text())
        assert metadata["weights"] == digest(path)
    net = LocalReadout(width).cuda().eval().requires_grad_(False)
    net.load_state_dict(w["weights"] if upstream else w)
    return net


def final_proposal(folder, scope, seed, width):
    if scope == "cylinder_low":
        path = HERE/f"proposal_{scope}_{seed}"/"final_low.pt"
    else:
        path = PRIOR/f"fit_{scope}"/f"{CENTER}_aligned_{seed}_{STEPS}.pt"
    return as_model(path,width,upstream=scope!="cylinder_low"),path


@torch.no_grad()
def issue(net, tensor, ids):
    return torch.cat([net(tensor["feat"][ix],tensor["scale"][ix]).cpu()
                      for ix in (ids[lo:lo+64] for lo in range(0,len(ids),64))])


def location(stem,scope,seed,design="blocked"):
    suffix = "" if design=="blocked" else f"_{design}"
    return HERE/f"{stem}_{scope}_{seed}{suffix}"


def run(scopes,seeds,design):
    device = frozen_state()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = True
    data = {r:load_data(r,device) for r in FIT+VALID}
    tr,va = (combine(CENTER,r,data) for r in (FIT,VALID))
    tm,vm = (rows(r,data).assign(prior=t["risk"].cpu().numpy()) for r,t in ((FIT,tr),(VALID,va)))
    for scope in scopes:
        allowed = retained(tm,scope)
        retained_validation = retained(vm,scope)
        folds = group_folds(tm,allowed,design)
        if design=="interleaved":
            by = lambda labels: tm.assign(fold=labels).groupby(["role","domain","rate","fold"]).size()
            pd.testing.assert_series_equal(by(folds),by(group_folds(tm,allowed)))
        width = tr["feat"].shape[-1]
        for seed in seeds:
            folder = location("proposal",scope,seed,design)
            folder.mkdir(exist_ok=True)
            models = {}
            predictions = torch.full((*tr["scale"].shape,2),float("nan"))
            for k in range(FOLDS):
                estimate = np.flatnonzero(folds==k)
                fit = allowed[folds[allowed]!=k]
                assert len(fit) + len(estimate) == len(allowed)
                model,receipt = fit_fold(tr,tm,fit,seed,STEPS,folder/f"fold{k}.pt")
                predictions[estimate] = issue(model,tr,estimate)
                models[str(k)] = dict(holdout=len(estimate), **receipt)
                print(scope,seed,k,receipt["fit"],len(estimate),flush=True)
            assert torch.isfinite(predictions[allowed]).all()
            if scope == "cylinder_low" and design == "blocked":
                _,fit_receipt = fit_fold(tr,tm,allowed,seed,STEPS,folder/"final_low.pt",
                                         val=(va,vm,retained_validation))
            else:
                fit_receipt = None
            final, path = final_proposal(folder,scope,seed,width)
            valid = issue(final,va,np.arange(len(vm)))
            train_rows = tm.assign(fold=folds, retained=(folds>=0)).drop(columns="prior")
            validation_rows = vm.assign(retained=vm.index.isin(retained_validation)).drop(columns="prior")
            train_rows.to_csv(folder/"train_rows.csv.gz",index=False)
            validation_rows.to_csv(folder/"validation_rows.csv.gz",index=False)
            np.savez_compressed(folder/"projection_coefficients.npz",train=predictions.numpy(),validation=valid.numpy())
            info = dict(scope=scope, seed=seed, design=design, code=digest(HERE/"fit_proposal.py"),
                        train=len(allowed), validation=len(retained_validation), withheld_conditions=4,
                        data={r:v["identity"] for r,v in data.items()}, folds=models,
                        final_path=str(path.relative_to(HERE.parent)), final_sha=digest(path),
                        final_augmented_fit=fit_receipt, coefficients_sha=digest(folder/"projection_coefficients.npz"))
            (folder/"identity.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scopes",nargs="+",choices=SCOPES,default=SCOPES)
    p.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=(42,))
    p.add_argument("--design",choices=("blocked","interleaved"),default="blocked")
    cli = p.parse_args()
    run(cli.scopes,cli.seeds,cli.design)
