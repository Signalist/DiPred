"""Fit matched source-fold heads and verify their genuinely out-of-fold utility."""

from context_data import CASE, FOLDS, MOTION, ROOT, SEEDS, SIGNED, STEPS, fold_plan, load_groups, subset, table

import argparse

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE, write
from fit_phase import GZIP, OUT as POINT, save, training, trusted
from history_basis import native_defaults
from kinematics_data import device, digest
from phase_corrector import PhaseHead, predict
from phase_regime_data import order
from strict_motion import OUT as STRICT, motion_only

OUT = ROOT/"crossfit"


def thaw(folder,pack,stage=STEPS):
    path = folder/f"step{stage}.pt"
    trusted(folder,path.name)
    net = PhaseHead(pack.shared.shape[1]).cuda().eval()
    net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
    return net


@torch.inference_mode()
def final_pair(pack,seed):
    s = thaw(POINT/str(seed)/SIGNED,pack)
    m = thaw(STRICT/str(seed)/"trained",pack)
    return predict(s,pack,SIGNED).cpu(),predict(m,pack,MOTION).cpu()


def crossfit(rows,fields,choice,scales,folders,stamp,smoke):
    source = motion_only(fields,rows,choice)
    truth = fields["y"].cuda()
    weights = truth.new_tensor([scales[k] for k in rows.domain])
    folds = fold_plan(rows)
    slots = pd.DataFrame(rows[CASE]).assign(inner_fold=folds)
    slots.to_csv(folders/"folds.csv.gz",index=False,compression=GZIP)
    material,draws,receipts = [],[],{}
    for fold in range(1 if smoke else FOLDS):
        subset_rows = rows.loc[folds!=fold]
        batch = order(subset_rows,8 if smoke else STEPS,42)
        assert not (folds[batch]==fold).any()
        assert all(len(set(x))==8 for x in batch)
        draw = pd.DataFrame(batch).stack().reset_index(name="source_index").assign(excluded_fold=fold)
        draws.append(draw)
        hold = np.flatnonzero(folds==fold)
        assert set(rows.loc[hold].input_sha256).isdisjoint(subset_rows.input_sha256)
        assert set(rows.loc[hold].target_sha256).isdisjoint(subset_rows.target_sha256)
        assert set(zip(rows.loc[hold].domain,rows.loc[hold].file)).isdisjoint(zip(subset_rows.domain,subset_rows.file))
        y = torch.as_tensor(hold,device=truth.device)
        pending = []
        for arm in (SIGNED,MOTION):
            p = folders/str(fold)/arm
            training(p,source,truth,weights,batch,arm,42,stamp,() if smoke else (STEPS,))
            receipts[f"{fold}/{arm}"] = digest(p/"receipt.json")
            if not smoke:
                pending.append(predict(thaw(p,source),source,arm,y).cpu())
            print(f"fold {fold} {arm}: {len(batch)} matched updates",flush=True)
        if pending:
            meta,data = subset(rows,fields,hold)
            evaluated = table(meta,data,choice,*pending)
            material.append(evaluated.assign(inner_fold=fold,source_index=hold))
    pd.concat(draws,ignore_index=True).to_csv(folders/"draws.csv.gz",index=False,compression=GZIP)
    if material:
        oof = pd.concat(material,ignore_index=True).sort_values("source_index",ignore_index=True)
        assert oof.input_sha256.tolist()==rows.input_sha256.tolist()
        assert oof.inner_fold.tolist()==folds.tolist()
        oof.to_csv(folders/"source_oof.csv.gz",index=False,compression=GZIP)
    return receipts


def run(smoke):
    target = ROOT/"crossfit_smoke" if smoke else OUT
    target.mkdir(exist_ok=True)
    (rows,fields),held,fixed,identity = load_groups(with_shear=not smoke)
    choice = fixed["anchor"]
    codes = ("PROTOCOL.md","context_data.py","fit_crossfit.py")
    spec = target/"definition.json"
    bases = {str(k):dict(signed=digest(POINT/str(k)/"aligned"/"receipt.json"),
                         motion=digest(STRICT/str(k)/"trained"/"receipt.json")) for k in SEEDS}
    write(spec,dict(code={k:digest(ROOT/k) for k in codes},source=identity,anchor=choice,
                    fixed=digest(COVERAGE/"receipt.json"),final_readouts=bases,smoke=smoke,
                    oof_seed=42,folds=FOLDS,updates_per_fold_arm=8 if smoke else STEPS))
    trained = crossfit(rows,fields,choice,fixed["fixed_risk"],target,digest(spec),smoke)
    if not smoke:
        cases = []
        for meta,data in held:
            packed = motion_only(data,meta,choice)
            for seed in SEEDS:
                s,m = final_pair(packed,seed)
                base = table(meta,data,choice,s,m).assign(seed=seed)
                native = (data["y"]-data["native"]).square().mean((1,2,3,4))
                history = (data["y"]-data["strict_history"]).square().mean((1,2,3,4))
                base = base.assign(native_wins=native.numpy()<history.numpy(),native_mse=native.numpy(),
                                   history_mse=history.numpy())
                cases.append(base)
            print(f"{len(meta)} registered held inputs scored with each frozen seed",flush=True)
        combined = pd.concat(cases,ignore_index=True)
        assert combined.groupby(CASE).seed.nunique().eq(len(SEEDS)).all()
        combined.to_csv(target/"held.csv.gz",index=False,compression=GZIP)
    save(target,definition=digest(spec),fits=trained,original_file_is_fold_unit=True,new_native_denoises=0,
         new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke)
