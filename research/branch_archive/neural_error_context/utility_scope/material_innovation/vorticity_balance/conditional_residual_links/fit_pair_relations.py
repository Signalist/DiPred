"""Fit conditional residual correlations and test source-calibrated offline transport."""

from joint_data import ARMS, LAGS, ROOT, TARGETS, Windows, descriptors, labels, pair_index

import argparse
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from hidden_cache import RECORD
from physical_fields import KEYS
from ridge_data import FOLDS
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"correlation_probe"
CHECKPOINTS = (120,240)
SEED = 42
COMPARISONS = ("lead_mismatch","orthogonal_control","source_table")
METRICS = ("mse","mae","updated_power")


class Reader(nn.Module):
    def __init__(self,inputs):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(inputs,40),nn.SiLU(),nn.Linear(40,20),nn.SiLU(),nn.Linear(20,2))
        nn.init.zeros_(self.layers[-1].weight)
        nn.init.zeros_(self.layers[-1].bias)

    def forward(self,common,edge):
        return self.layers(torch.cat((common,edge),dim=-1)).tanh()


@dataclass
class PairPack:
    shared: torch.Tensor
    edge: dict
    target: object
    rows: pd.DataFrame
    scope: str


def prepare(item):
    prior = item.prior
    past = torch.cat((prior.support_key,prior.support_error,prior.support_motion),dim=1)
    features,conditions = descriptors(prior.query,item.clean,past)
    actual = labels(item.truth,prior.anchor)
    scope = "source" if item.panel is None else item.panel.scope
    assert features.shape[:-1]==actual.cosine.shape[:-1]
    assert all(t.isfinite().all() for t in (features,actual.cosine,*conditions.values()))
    return PairPack(features,conditions,actual,item.rows,scope)


@torch.no_grad()
def file_mean(t,rows):
    # Files are weighted equally before calculating each rate's supervised table.
    return torch.stack([t[ix].mean(0) for ix in rows.groupby("file").indices.values()]).mean(0)


def domains(rows):
    return rows.groupby(["medium","rate"]).indices.items()


@torch.no_grad()
def tables(source):
    table,scale = {},{}
    y = source.target
    for key,idx in domains(source.rows):
        meta = source.rows.iloc[idx]
        valid = y.valid[idx]
        correlation = file_mean(y.cosine[idx]*valid,meta)
        count = file_mean(valid.float(),meta)
        # The static relation knows lead and lag and is averaged over spatial tiles.
        static = correlation.mean((1,2))/count.mean((1,2)).clamp_min(1e-7)
        table[key] = static[:,None,None].expand_as(correlation)
        scale[key] = file_mean(y.power[idx],meta).sqrt()
    return table,scale


def match_table(table,rows):
    return torch.stack([table[key] for key in zip(rows.medium,rows.rate)])


def error(p,y,valid):
    return ((p-y).square()*valid).sum()/valid.sum().clamp_min(1)


@torch.no_grad()
def estimate(net,pack,arm):
    return torch.cat([net(a,b) for a,b in zip(pack.shared.split(32),pack.edge[arm].split(32))])


def train(folder,source,held,draws,arm,stamp,checkpoints):
    features = source.shared.shape[-1]+source.edge[arm].shape[-1]
    torch.manual_seed(SEED)
    net = Reader(features).cuda()
    if (folder/"receipt.json").exists():
        assert verify(folder)["definition"]==stamp
        return features
    folder.mkdir(parents=True,exist_ok=True)
    optimizer = torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.001)
    log,dev = [],[]
    since = perf_counter()
    for step,draw in enumerate(draws,1):
        idx = torch.as_tensor(draw,device=source.shared.device)
        y,ok = source.target.cosine[idx],source.target.valid[idx]
        p = net(source.shared[idx],source.edge[arm][idx])
        loss = error(p,y,ok)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        total = torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        decoder = net.layers[-1].weight.grad.norm()
        encoder = net.layers[0].weight.grad.norm()
        if step==1:
            assert torch.count_nonzero(p)==0 and decoder>0
        if step==2:
            assert encoder>0
        optimizer.step()
        metrics = torch.stack((loss,error(p[...,0],y[...,0],ok[...,0]),
                               error(p[...,1],y[...,1],ok[...,1]),total,encoder,decoder))
        log.append([step,perf_counter()-since,*metrics.detach().cpu().tolist()])
        if step in checkpoints:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
        if step%40==0:
            for panel in held:
                q = estimate(net,panel,arm)
                y,valid = panel.target.cosine,panel.target.valid
                for i,target in enumerate(TARGETS):
                    mask = valid[...,i]
                    diff = ((q[...,i]-y[...,i]).square()*mask).sum((1,2,3))/mask.sum((1,2,3)).clamp_min(1)
                    value = file_mean(diff,panel.rows)
                    dev.append([step,panel.scope,target,float(value)])
    cols = ("step","seconds","joint_mse","residual_mse","increment_mse","gradient","encoder_grad","decoder_grad")
    trace = pd.DataFrame(log,columns=cols)
    assert np.isfinite(trace.to_numpy()).all()
    trace.to_csv(folder/"train.csv",index=False)
    if dev:
        pd.DataFrame(dev,columns=("step","scope","target","mse")).to_csv(folder/"validation.csv",index=False)
    save_receipt(folder,"receipt.json",definition=stamp,arm=arm,updates=len(draws),
                 parameters=sum(v.numel() for v in net.parameters()),
                 samples=sum(map(len,draws)),new_native_denoises=0)
    return features


def calibrate(pred,pack,scale):
    target = pack.target
    length = match_table(scale,pack.rows)
    p = pred*length
    y = target.inner
    active = target.valid
    factors = {}
    _,_,lags,_ = pair_index(pred.device)
    for key,idx in domains(pack.rows):
        meta = pack.rows.iloc[idx]
        xy = file_mean(p[idx]*y[idx]*active[idx],meta)
        xx = file_mean(p[idx].square()*active[idx],meta)
        coeffs = []
        for lag in LAGS:
            take = lags==lag
            factor = (xy[take].mean((0,1,2))/xx[take].mean((0,1,2)).clamp_min(1e-20)).clamp(-2,2)
            coeffs.append(factor)
        factors[key] = torch.stack(coeffs)
    return factors


def summary_rows(pred,pack,scale,coeffs,arm,step):
    y = pack.target
    later,_,lags,_ = pair_index(pred.device)
    idx = (lags==LAGS[1]).long()
    amount = pred*match_table(scale,pack.rows)
    coeffs = match_table(coeffs,pack.rows)[:,idx,None,None,:]
    delta = coeffs*amount
    diff = pred-y.cosine
    features = (diff.square(),diff.abs(),pred,y.cosine,y.power,2*delta*y.inner,delta.square(),2*amount*y.inner,amount.square())
    vals = [((v*y.valid).sum((2,3))/y.valid.sum((2,3)).clamp_min(1)).cpu().numpy() for v in features]
    cols = ("mse","mae","estimated_cosine","actual_cosine","base_power","alignment","action_power",
            "unscaled_alignment","unscaled_power")
    sizes = y.valid.sum((2,3)).cpu().numpy()
    rows = []
    meta = pack.rows[KEYS].reset_index(drop=True).assign(medium=pack.rows.medium.to_numpy(),scope=pack.scope,
                                                        arm=arm,checkpoint=step)
    for j,(time,lag) in enumerate(zip(later.cpu().numpy()+1,lags.cpu().numpy())):
        for k,target in enumerate(TARGETS):
            row = meta.assign(lead=time,lag=lag,target=target,tiles=sizes[:,j,k],
                              **{name:v[:,j,k] for name,v in zip(cols,vals)})
            rows.append(row)
    return rows


def aggregate(scores,out):
    keys = ["scope","medium","group","file","rate","lag","target","arm","checkpoint"]
    data = scores.assign(updated_power=scores.base_power-scores.alignment+scores.action_power,
                         unscaled_error=scores.base_power-scores.unscaled_alignment+scores.unscaled_power)
    nums = [*METRICS,"estimated_cosine","actual_cosine","base_power","alignment","action_power","unscaled_error","tiles"]
    file = data.groupby(keys,as_index=False)[nums].mean()
    file.to_csv(out/"file_scores.csv.gz",index=False,compression=GZIP)
    resample = np.random.default_rng(604193)
    comparisons = []
    for epoch in CHECKPOINTS:
        active = file[file.checkpoint.isin((0,epoch))]
        dimensions = ["scope","medium","lag","target"]
        for tag,chunk in active.groupby(dimensions):
            row = dict(zip(dimensions,tag),checkpoint=epoch)
            for arm in ("aligned",*COMPARISONS):
                if arm not in set(chunk.arm):
                    continue
                measures = chunk[chunk.arm.eq(arm)].groupby("rate")[nums].mean()
                a = measures.mean()
                gain = 100*(1-measures.updated_power/measures.base_power).mean()
                comparisons.append(dict(**row,arm=arm,metric="absolute",reference="",
                    candidate=float(a.mse),reference_score=float(a.base_power),gain_pct=float(gain),
                    mae=float(a.mae),actual_cosine=float(a.actual_cosine),estimated_cosine=float(a.estimated_cosine),
                    twice_alignment=float(a.alignment),action_power=float(a.action_power)))
            for ref in COMPARISONS:
                for metric in METRICS:
                    groups = chunk[chunk.arm.isin(("aligned",ref))].pivot(
                        index=["group","file"],columns=["arm","rate"],values=metric)
                    if groups.empty or "aligned" not in groups:
                        continue
                    assert groups.notna().all().all(),(tag,ref,metric)
                    u,v = groups.aligned.to_numpy(),groups[ref].to_numpy()
                    if not np.isfinite(v).all() or v.mean()<=0:
                        continue
                    n = len(np.unique(groups.index.get_level_values("group")))
                    per_group = groups.groupby(level="group")
                    totals = per_group.sum()
                    choices = resample.integers(0,n,size=(3000,n))
                    res_a,res_b = (totals[k].to_numpy()[choices].sum(1) for k in ("aligned",ref))
                    g = 100*(1-res_a/res_b).mean(axis=1)
                    a,b = u.mean(0),v.mean(0)
                    lo,hi = np.quantile(g,[.025,.975])
                    comparisons.append(dict(**row,arm="aligned",metric=metric,reference=ref,
                        candidate=a.mean(),reference_score=b.mean(),gain_pct=100*(1-a/b).mean(),
                        group_lo=lo,group_hi=hi,groups=n,files=len(u)))
    results = pd.DataFrame(comparisons)
    results.to_csv(out/"comparisons.csv",index=False)
    return results


def run(smoke):
    dest = ROOT/"probe_smoke" if smoke else OUT
    dest.mkdir(exist_ok=True)
    bank = Windows()
    files = ("PROTOCOL.md","joint_data.py","fit_pair_relations.py")
    spec = dest/"definition.json"
    write(spec,dict(code={name:sha_file(ROOT/name) for name in files},data=bank.bank.provenance,
                    cache=sha_file(RECORD/"receipt.json"),frozen=bank.hashes,seed=SEED,smoke=smoke,
                    sampler=sha_file(EDGE/"42"/"receipt.json"),lags=LAGS,controls=ARMS,held_loss_only=True))
    stamp = sha_file(spec)
    scores,sources,fits = [],[],{}
    for index in range(1 if smoke else len(FOLDS)):
        sample,held,draws = bank.fold(index)
        source = prepare(sample)
        held = [prepare(item) for item in held]
        if not smoke:
            pooled,scale = tables(source)
            est = match_table(pooled,source.rows)
            c = calibrate(est,source,scale)
            sources.extend(summary_rows(est,source,scale,c,"source_table",0))
            for p in held:
                scores.extend(summary_rows(match_table(pooled,p.rows),p,scale,c,"source_table",0))
        for arm in ARMS:
            folder = dest/str(index)/arm
            checkpoint = () if smoke else CHECKPOINTS
            width = train(folder,source,held,draws[:8 if smoke else CHECKPOINTS[-1]],arm,stamp,checkpoint)
            receipt = folder/"receipt.json"
            fits[f"{index}/{arm}"] = sha_file(receipt)
            for step in checkpoint:
                net = Reader(width).cuda().eval()
                path = folder/f"step{step}.pt"
                assert verify(folder)["products"][path.name]==sha_file(path)
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
                fitted = estimate(net,source,arm)
                coeffs = calibrate(fitted,source,scale)
                sources.extend(summary_rows(fitted,source,scale,coeffs,arm,step))
                for p in held:
                    scores.extend(summary_rows(estimate(net,p,arm),p,scale,coeffs,arm,step))
            print(f"Fold {index}: {arm}, {8 if smoke else CHECKPOINTS[-1]} matched updates.",flush=True)
    if scores:
        tab = pd.concat([*sources,*scores],ignore_index=True)
        tab.to_csv(dest/"pair_windows.csv.gz",index=False,compression=GZIP)
        results = aggregate(tab,dest)
        print(results.query('scope!="source" and checkpoint==240 and metric=="mse"')[
            ["medium","target","lag","reference","gain_pct","group_lo","group_hi"]].round(5).to_string(index=False))
    save_receipt(dest,"receipt.json",definition=stamp,fits=fits,truth_free_features=True,
                 previous_truth_use_offline=True,new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true")
    args = p.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.smoke)
