"""Fit three matched readouts on top of a fixed observation-only prediction."""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from acquire_poitiers import sha_file, write
from issue_view import COMMON, PLAN, VIEWS, area, artifact, central_crop, raw_fields
from matched_modality import ISSUE, TARGET, paths, validate
from register_modality import register
from ridge_data import FOLDS, SCALE, features, fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP, measurements
from score_view import share_model_fold
from train_ridge import BATCH, LR, RUNS, Residual, schedule

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "runs"
ARMS = ("raw", "normalized", "zero_native")
STEPS = (160, 320)
PAIRS = (("normalized","raw"), ("normalized","zero_native"), ("raw","zero_native"),
         ("normalized","frozen_history"), ("raw","frozen_history"), ("zero_native","frozen_history"),
         ("normalized","ordinary_ridge"))


class Readout(Residual):
    def __init__(self):
        super().__init__()
        self.enter = nn.Conv3d(18, self.enter.out_channels, 3, padding=1)


def feature_views(x, history, proxy, native, rate):
    z = features(x, history, proxy, native, rate)
    observed = F.avg_pool3d(x, (1, 2, 2))
    rms = (observed - observed.mean(2, keepdim=True)).square().mean(2, keepdim=True).sqrt()
    relative = rms.clamp_min(.02) / SCALE
    local = relative.log().expand(-1, -1, z.shape[2], -1, -1)
    shared, unique = z[:, :-2], z[:, -2:]
    return {key: torch.cat((shared, v, local), dim=1) for key, v in
            (("raw",unique), ("normalized",unique/relative), ("zero_native",torch.zeros_like(unique)))}


def frozen_center(x, h, proxy, b, rate, fold, seed, frozen):
    z = features(x, h, proxy, b, rate)
    path = RUNS / f"history_anchor_without_native_{seed}_{fold}" / "step320.pt"
    assert sha_file(path) == frozen[f"{seed}_{fold}_without_native"]
    base = Residual().cuda().eval()
    base.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    ablated = torch.cat((z[:,:-2],torch.zeros_like(z[:,-2:])),dim=1)
    return h + base(ablated)


def binding():
    history_models = read_json(PLAN)["head_weights"]
    target = read_json(TARGET)
    base_issue, base_y = paths()
    validate(base_issue)
    assert sha_file(base_y) == target["tensor"]
    blob = torch.load(base_issue, map_location="cpu", weights_only=False)
    y = torch.load(base_y, map_location="cpu", weights_only=True)["y"]
    assert len(blob["rows"]) == 64 and y.shape == blob["x"].shape
    proof = dict(protocol=sha_file(ROOT/"PROTOCOL.md"), implementation=sha_file(__file__), source=sha_file(ISSUE),
                 target=sha_file(TARGET), clock_view_registry=sha_file(PLAN), frozen=history_models,
                 updates=list(STEPS), arms=list(ARMS), training_data="measured development originals only")
    lock = ROOT/"binding.json"
    if lock.exists():
        assert read_json(lock) == proof
    else:
        write(lock,proof)
    return blob,y,history_models


@torch.no_grad()
def source(blob, y, frozen, fold, seed):
    shared = blob["shared"]
    h, native = (shared[k].cuda() for k in ("strong_state_history","native"))
    strict = torch.stack([v["strict_full"] for v in blob["pred"].values()]).mean(0).cuda()
    x = blob["x"].cuda()
    rates = torch.tensor([r["rate"] for r in blob["rows"]],device=x.device)
    anchor = frozen_center(x,h,strict,native,rates,fold,seed,frozen)
    return feature_views(x, h, strict, native, rates), anchor, y.cuda()


def train(z, anchor, y, order, folder):
    model = Readout().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=.0001)
    logs = []
    products = {}
    for step, index in enumerate(order, 1):
        idx = torch.as_tensor(index, device=z.device)
        d = model(z[idx])
        field = ((anchor[idx]+d-y[idx])/SCALE).square()
        loss = field.mean()
        if step == 1:
            assert d.abs().max().item() == 0
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(), 1)
        optimizer.step()
        if step in (1,2) or step % 20 == 0:
            logs.append((step, loss.item(), grad.item(), d.square().mean().item(),
                        field[:,:,:5].mean().item(), field[:,:,5:15].mean().item(), field[:,:,15:].mean().item()))
        if step in STEPS:
            checkpoint = folder / f"step{step}.pt"
            torch.save(model.state_dict(),checkpoint)
            products[checkpoint.name] = sha_file(checkpoint)
    assert np.isfinite(logs).all() and logs[1][2] > 0
    with (folder/"training.csv").open("w") as stream:
        cols = ("step","mse_scaled","gradient","correction_m_s2","first5_scaled","middle10_scaled","last5_scaled")
        log = csv.writer(stream)
        log.writerow(cols)
        log.writerows(logs)
    products["training.csv"] = sha_file(folder/"training.csv")
    write(folder/"receipt.json",dict(binding=sha_file(ROOT/"binding.json"), products=products,
          params=sum(v.numel() for v in model.parameters()), updates=max(STEPS), windows_per_update=BATCH,
          batch_order=sha_file(folder/"batches.json")))


def model_path(seed, fold, arm):
    return WEIGHTS / f"{seed}_{fold}_{arm}"


def fit(blob, y, frozen, seed):
    for fold, groups in enumerate(FOLDS):
        ids, _ = fold_arrays(blob["rows"],groups)
        z, anchor, truth = source(blob,y,frozen,fold,seed)
        order = schedule(ids,seed)
        for arm in ARMS:
            part = model_path(seed,fold,arm)
            part.mkdir(parents=True,exist_ok=True)
            if not (part/"receipt.json").exists():
                write(part/"batches.json",order)
                torch.manual_seed(seed)
                train(z[arm],anchor,truth,order,part)
            else:
                assert read_json(part/"batches.json")==order
            print("trained",seed,fold,arm,flush=True)


def restore(seed,fold,arm,step):
    part = model_path(seed,fold,arm)
    proof = read_json(part/"receipt.json")
    path = part/f"step{step}.pt"
    assert proof["binding"]==sha_file(ROOT/"binding.json") and proof["products"][path.name]==sha_file(path)
    m = Readout().cuda().eval()
    m.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
    return m


def rows_for(meta, preds, truth, seed, step, domain, view, stride):
    valid = torch.ones((len(truth),*truth.shape[2:]),dtype=torch.bool)
    result=[]
    for name, p in preds.items():
        leads=measurements(meta,name,seed,p,truth,valid)
        for row in leads:
            row.update(stage=domain, view=view, stride=stride, checkpoint=step)
        result.extend(leads)
    return result


@torch.no_grad()
def evaluate(blob, y, frozen, seeds):
    result=[]
    for seed in seeds:
        for fold, groups in enumerate(FOLDS):
            _, ids = fold_arrays(blob["rows"], groups)
            z, anchor, _ = source(blob,y,frozen,fold,seed)
            for step in STEPS:
                pred={a:(anchor[ids] + restore(seed,fold,a,step)(z[a][ids])).cpu() for a in ARMS}
                pred["frozen_history"] = anchor[ids].cpu()
                pred["ordinary_ridge"] = blob["shared"]["ordinary_ridge"][ids]
                indices = [blob["rows"][j] for j in ids]
                for rate in (1,2):
                    sub=[i for i,row in enumerate(indices) if row["rate"]==rate]
                    result.extend(rows_for([indices[i] for i in sub],{k:t[sub] for k,t in pred.items()},
                                          y[[ids[i] for i in sub]],seed,step,"original","complete",4*rate))
    for record in register()["original_records"]:
        fold=share_model_fold(record)
        observed=artifact(record)
        proof=read_json(observed.with_suffix(".json"))
        assert proof["tensor"]==sha_file(observed) and proof["definition"]==sha_file(PLAN)
        pack=torch.load(observed,map_location="cpu",weights_only=False)
        cuts,target,_=raw_fields(record,"target")
        truth=area(central_crop(target),COMMON)
        for view in VIEWS:
            fields=pack["predictions"][view]
            h,b=(fields[k].cuda() for k in ("strong_state_history","native"))
            x=pack["data"][view].cuda()
            strict=torch.stack([fields[f"{s}_strict_full"] for s in (7,42,109)]).mean(0).cuda()
            rate=torch.full((len(x),),2,device=x.device)
            z=feature_views(x,h,strict,b,rate)
            rows=[row for row in pack["rows"] if row["view"]==view]
            assert cuts==[(q["boundary"],q["stride"]) for q in rows]
            for seed in seeds:
                anchor=frozen_center(x,h,strict,b,rate,fold,seed,frozen)
                ps={a:(anchor+restore(seed,fold,a,320)(z[a])).cpu() for a in ARMS}
                ps.update(frozen_history=anchor.cpu(),ordinary_ridge=fields["ordinary_ridge"])
                predictions={k:central_crop(p).contiguous() if view=="complete" else area(p,COMMON) for k,p in ps.items()}
                for stride in (7,8):
                    idx=[j for j,r in enumerate(rows) if r["stride"]==stride]
                    result.extend(rows_for([rows[j] for j in idx],{k:p[idx] for k,p in predictions.items()},
                                          truth[idx],seed,320,"view_clock",view,stride))
    return pd.DataFrame(result)


def summary(raw):
    result=[]
    source = raw[raw.stage.eq("original")].assign(stride=0)
    data = pd.concat([raw,source],ignore_index=True)
    for (stage,view,stride,step),scope in data.groupby(["stage","view","stride","checkpoint"]):
        for metric in ("mse","dynamic","mean_field","first","early5","late5","lag1","lag4"):
            for seed,subset in ((0,scope),*scope.groupby("seed")):
                table=subset.groupby(["group","file","arm"])[metric].mean().unstack()
                assert len(table)==16
                for a,b in PAIRS:
                    result.append(dict(stage=stage,view=view,stride=stride,checkpoint=step,metric=metric,seed=seed,
                                       arm=a,reference=b,**boot(table[[a,b]],gain)))
    return pd.DataFrame(result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,action="append")
    args=parser.parse_args()
    seeds=sorted(set(args.seed or [42]))
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    for seed in seeds:
        fit(blob,y,frozen,seed)
    raw=evaluate(blob,y,frozen,seeds)
    key=["stage","view","stride","file","origin","seed","checkpoint","arm"]
    assert raw.groupby(key).lead.nunique().eq(20).all() and not raw.duplicated([*key,"lead"]).any()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    out=ROOT/("pilot" if len(seeds)==1 else "scores")
    out.mkdir(exist_ok=True)
    raw.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    table=summary(raw)
    table.to_csv(out/"paired.csv",index=False)
    write(out/"receipt.json",dict(binding=sha_file(ROOT/"binding.json"),rows=len(raw),seeds=seeds,
         new_denoises=0,products={p.name:sha_file(p) for p in out.glob("*.csv*")}))
    print(table.query('stage=="original" and stride==0 and checkpoint==320 and seed==0 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
