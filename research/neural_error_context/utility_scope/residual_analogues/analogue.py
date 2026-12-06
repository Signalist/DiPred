"""Matched cross-file residual analogy and leave-file-out amplitude calibration."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from analyze_alignment import paired, render
from fit_material import METRICS, REFERENCES, banks, set_device
from frozen_inputs import dependencies
from kinematics_data import digest
from learned_basis import ANCHOR, BLOCKS, HISTORY, field_from, tiles
from physical_metrics import rows
from state_data import CHECKPOINT

HERE = Path(__file__).resolve().parent
OUT = HERE/"records"
MODES = ("activity","observed","history","native_query","displaced","unsigned")
COUNTS = (4,8)
DOMAINS = ("source","numerical_controlled_cylinder","rayleigh_benard")
GROUPS = ("panel","domain","stratum","rate","k")
ID = ("panel","role","domain","file","member","origin","rate","stratum")


def patch_vector(x):
    return tiles(x).flatten(1,2).flatten(2).transpose(0,1)


def coarsened(x):
    # Two by four fixed spatial averages on the physical tile.
    t = tiles(x)
    return t.unflatten(-2,(2,4)).unflatten(-1,(4,4)).mean((-1,-3))


def describe(query, compact):
    full = patch_vector(query)
    unit = full.square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    small = coarsened(query).flatten(1,2)
    starts = small[:,:,:,0]
    ends = small[:,:,:,-1]
    middle = small.mean(3)
    low = torch.cat((starts,middle,ends-starts),dim=2).flatten(2).transpose(0,1)
    return (low/unit).asinh() if compact else low


def features(bank):
    x = bank["x"]
    last = x[:,:,-1:]
    obs_motion = x.diff(dim=2)
    # The activity condition excludes all forecast fields.
    early = patch_vector(obs_motion[:,:,:9]).square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    late = patch_vector(obs_motion[:,:,-9:]).square().mean(-1,keepdim=True).sqrt().clamp_min(1e-7)
    signal = patch_vector(x-x.mean(2,keepdim=True)).square().mean(-1,keepdim=True).sqrt().clamp_min(5e-6)
    act = torch.cat(((early*late).sqrt().log(),.5*(late/early).log()),dim=-1)
    support = bank["support"]
    observed = torch.cat([describe(z,False)/signal for z in
                          (last,x[:,:,-6:-5]-last,support[:,:,:4],support[:,:,4:8],support[:,:,8:12])],dim=-1).asinh()
    innovation = bank["native"]-bank[HISTORY]
    arms = {"history":bank["empirical"]-bank[HISTORY],"native_query":innovation,
            "displaced":innovation.roll((8,16),(-2,-1)),"unsigned":innovation.abs()}
    future = {k:[describe(z,True) for z in v.split(BLOCKS,dim=2)] for k,v in arms.items()}
    return act,observed,future


def standardize(train,test):
    mean = train.mean(1,keepdim=True)
    std = train.std(1,unbiased=False,keepdim=True).clamp_min(.025)
    return (train-mean)/std,(test-mean)/std


def file_grid(labels):
    identifiers, file_id = np.unique(labels.file.to_numpy(),return_inverse=True)
    members = [np.flatnonzero(file_id==j) for j in range(len(identifiers))]
    # -1 represents padding, which is masked prior to minimization.
    grid = np.full((len(members),max(map(len,members))),-1)
    for j,g in enumerate(members):
        grid[j,:len(g)] = g
    return torch.as_tensor(grid,device="cuda")


def common_pool(fit, query, grid, eligible):
    motion = torch.cdist(query,fit).square()
    by_file = motion[:,:,grid.clamp_min(0)].masked_fill(grid.lt(0),float("inf"))
    score,pos = by_file.min(-1)
    if eligible is not None:
        score = score.masked_fill(~eligible[None],float("inf"))
    near = score.argsort(dim=-1,stable=True)[...,:min(24,grid.shape[0]-int(eligible is not None))]
    assert torch.isfinite(score.gather(-1,near)).all()
    return grid[near,pos.gather(-1,near)]


def gather(values, selected):
    return values[torch.arange(values.shape[0],device=values.device)[:,None,None],selected]


def ranking(fit, query, pool):
    d = (gather(fit,pool)-query.unsqueeze(2)).square().mean(-1)
    return d


def neighbors(act, obs, extras, t, u, file_ix, labels, mask_same, batch=24):
    a1,a2 = standardize(act[:,t],act[:,u])
    o1,o2 = standardize(obs[:,t],obs[:,u])
    grid = file_grid(labels.iloc[t])
    v1,v2 = zip(*(standardize(extra[:,t],extra[:,u]) for extra in extras))
    fit_extra, query_extra = dict(zip(MODES[2:],v1)),dict(zip(MODES[2:],v2))
    records = {k:[] for k in MODES}
    group_first = grid[:,0].cpu().numpy()
    for j in range(0,len(u),batch):
        s = slice(j,j+batch)
        eligibility = file_ix[u[s],None]!=file_ix[t][None]
        pool = common_pool(a1,a2[:,s],grid,torch.as_tensor(eligibility[:,group_first],device="cuda") if mask_same else None)
        d = ranking(o1,o2[:,s],pool)
        records["activity"].append(pool[:,:,:max(COUNTS)])
        records["observed"].append(pool.gather(-1,d.argsort(dim=-1,stable=True)[...,:max(COUNTS)]))
        for mode in MODES[2:]:
            qd = ranking(fit_extra[mode],query_extra[mode][:,s],pool)
            records[mode].append(pool.gather(-1,(d+qd).argsort(dim=-1,stable=True)[...,:max(COUNTS)]))
    return {k:torch.cat(v,dim=1) for k,v in records.items()}


def vectors(target, choices, k):
    return {mode:gather(target,idx[:,:,:k]).mean(2) for mode,idx in choices.items()}


def to_image(data, t):
    return field_from(data.transpose(0,1).reshape(-1,4,4,2,t,8,16))


def aggregate_terms(d,e):
    return (d*e).flatten(1).mean(1),d.square().flatten(1).mean(1)


def scale_from_files(parts,index):
    stats = pd.DataFrame(parts.cpu().numpy(),columns=["dot","energy"]).assign(file=index.file.to_numpy())
    m = stats.groupby("file")[["dot","energy"]].mean().mean()
    return float(np.clip(m["dot"]/max(1e-14,m["energy"]),0,1))


def max_donor_cosine(donor_y, index, target):
    unit_y = F.normalize(target,dim=-1,eps=1e-12)
    case = F.normalize(gather(donor_y,index),dim=-1,eps=1e-12)
    return (case*unit_y.unsqueeze(2)).sum(dim=-1).amax(-1)


def group_eval(bank, labels,t,u,all_features,file_ix):
    result,geo,links,scales = [],[],[],[]
    act,obs,query = all_features
    raw = (bank["y"]-bank[ANCHOR])
    offset = np.cumsum((0,)+BLOCKS)
    fits = {(m,k):[] for m in MODES for k in COUNTS}
    points = {(m,k):[] for m in MODES for k in COUNTS}
    eq = {(m,k):[] for m in MODES for k in COUNTS}
    for block,nf in enumerate(BLOCKS):
        f = slice(offset[block],offset[block+1])
        ea,eb = patch_vector(raw[t,:,f]),patch_vector(raw[u,:,f])
        same = [query[m][block] for m in MODES[2:]]
        crossfit = neighbors(act,obs,same,t,t,file_ix,labels,True)
        retrieval = neighbors(act,obs,same,t,u,file_ix,labels,False)
        mean_train = torch.stack([ea[:,np.flatnonzero(file_ix[t]==j)].mean(1) for j in np.unique(file_ix[t])]).mean(0)
        for k in COUNTS:
            in_fit = vectors(ea,crossfit,k)
            observed = vectors(ea,retrieval,k)
            radius = observed["observed"].norm(dim=-1,keepdim=True)
            for m,d in observed.items():
                base_dirs = F.normalize(d,dim=-1,eps=1e-12)
                true_dirs = F.normalize(eb,dim=-1,eps=1e-12)
                signed = (base_dirs*true_dirs).sum(-1)
                stripped = (F.normalize((d-mean_train[:,None]),dim=-1,eps=1e-12)*
                            F.normalize((eb-mean_train[:,None]),dim=-1,eps=1e-12)).sum(-1)
                same_energy = radius*base_dirs
                dot,power = aggregate_terms(to_image(in_fit[m],nf),raw[t,:,f])
                fits[m,k].append(torch.stack((dot,power),dim=-1)*nf/20)
                points[m,k].append(to_image(d,nf))
                eq[m,k].append(to_image(same_energy,nf))
                compact = torch.stack((signed.mean(0),signed.gt(0).float().mean(0),stripped.mean(0),
                                       max_donor_cosine(ea,retrieval[m][:,:,:k],eb).mean(0),
                                       d.square().mean((0,2)),same_energy.square().mean((0,2)),
                                       (d*eb).mean((0,2))),dim=-1).cpu().numpy()
                stats = pd.DataFrame(compact,columns=["cosine","positive","centered_cosine","oracle_donor_cosine",
                                                      "raw_energy","equal_energy","raw_dot"])
                geo.append(pd.concat([labels.iloc[u][list(ID)].reset_index(drop=True),stats],axis=1).assign(
                    window=u,k=k,block=block+1,arm=m))
        for m in MODES:
            donor = t[retrieval[m].transpose(0,1).cpu().numpy()].reshape(-1,max(COUNTS))
            meta = dict(window=np.repeat(u,16), tile=np.tile(np.arange(16),len(u)), block=block+1,arm=m)
            meta.update({f"donor{j+1}":donor[:,j] for j in range(max(COUNTS))})
            links.append(pd.DataFrame(meta))
    y,p = bank["y"][u],bank[ANCHOR][u]
    info = labels.iloc[u].to_dict("records")
    for k in COUNTS:
        for m in REFERENCES:
            result.extend(dict(r,k=k) for r in rows(info,m,bank[m][u],y,p))
        for m in MODES:
            scale = scale_from_files(sum(fits[m,k]),labels.iloc[t])
            scales.append(dict(domain=labels.domain.iloc[u[0]],rate=labels.rate.iloc[u[0]],k=k,arm=m,alpha=scale))
            d = torch.cat(points[m,k],dim=2)
            eq_d = torch.cat(eq[m,k],dim=2)
            for variant,delta in (("calibrated",scale*d),("equal",eq_d),("raw",d)):
                result.extend(dict(r,k=k) for r in rows(info,m+"_"+variant,p+delta,y,p))
    return result,geo,links,scales


def save(root,physical,detail,links,scales,labels):
    physical = pd.DataFrame(physical)
    physical.to_csv(root/"physical_leads.csv.gz",index=False)
    detail = pd.concat(detail,ignore_index=True)
    detail.to_csv(root/"orientations.csv.gz",index=False)
    pd.concat(links,ignore_index=True).to_csv(root/"neighbors.csv.gz",index=False)
    labels.to_csv(root/"windows.csv",index_label="window")
    pd.DataFrame(scales).to_csv(root/"fit_scales.csv",index=False)
    file_key = list(GROUPS)+["role","file","arm"]
    full = physical.assign(first=physical.mse.where(physical.lead.eq(1)),
                           early5=physical.mse.where(physical.lead.le(5)),
                           late5=physical.mse.where(physical.lead.ge(16)))
    file = full.groupby(file_key)[list(METRICS)].mean().reset_index()
    file.to_csv(root/"files.csv.gz",index=False)
    file.groupby(list(GROUPS)+["arm"])[list(METRICS)].mean().to_csv(root/"absolute.csv")
    contrasts = []
    for group,g in file.groupby(list(GROUPS)):
        for mode in ("calibrated","raw","equal"):
            focal = "native_query_"+mode
            refs = [ANCHOR]+[b+"_"+mode for b in ("history","observed","activity","displaced","unsigned")]
            for b in refs:
                for metric in ("mse","dynamic","mean_field","lag1","lag4","first","early5","late5"):
                    stats = paired(g[g.arm.isin((focal,b))],metric,"arm",focal,b)
                    contrasts.append(dict(zip(GROUPS,group),arm=focal,reference=b,metric=metric,**stats))
    pd.DataFrame(contrasts).to_csv(root/"paired.csv",index=False)
    detail.groupby(file_key+["block"])[["cosine","positive","centered_cosine","oracle_donor_cosine","raw_energy",
                                      "equal_energy","raw_dot"]].mean().to_csv(root/"orientation_files.csv")
    curve = physical[physical.k.eq(8)].groupby([*file_key,"lead"]).mse.mean().groupby(
        level=[*GROUPS,"arm","lead"]).mean().reset_index()
    curve.to_csv(root/"curves.csv",index=False)
    display = dict(native="Native DiPred",simple_refit="Frozen SimpleRes",prior_final="Strong point",
                   native_query_calibrated="Native query",observed_calibrated="Observed history",
                   history_calibrated="History query",displaced_calibrated="Displaced Native")
    for (panel,domain,stratum,rate,_),g in curve.groupby(list(GROUPS)):
        render(g.pivot(index="lead",columns="arm",values="mse"),display,root/f"{panel}_{domain}_{stratum}_rate{rate}")
    return len(physical),len(detail)


def audit_features(bank, size):
    sample = {k:v[:size] for k,v in bank.items()}
    original = features(sample)
    poison = dict(sample,y=torch.full_like(sample["y"],float("nan")),
                  simple_refit=torch.full_like(sample[ANCHOR],float("nan")))
    altered = features(poison)
    assert all(torch.equal(a,b) for a,b in zip(original[:2],altered[:2]))
    assert all(torch.equal(a,b) for k in original[2] for a,b in zip(original[2][k],altered[2][k]))
    return True


@torch.inference_mode()
def main(root):
    set_device()
    root.mkdir(parents=True,exist_ok=True)
    data,indexes,source = banks()
    labels = pd.concat([i.assign(split="fit" if n<2 else "development") for n,i in enumerate(indexes)],ignore_index=True)
    chosen = labels.domain.isin(DOMAINS).to_numpy()
    fields = {k:torch.cat([d[k] for d in data])[chosen] for k in set(REFERENCES)|{"x","y","support"}}
    labels = labels.loc[chosen].reset_index(drop=True)
    labels["same_issue"] = labels.duplicated(["domain","file","origin","member","rate"],keep="first")
    file_ix = pd.factorize(labels.domain+"/"+labels.file)[0]
    descriptor = features(fields)
    invariance = audit_features(fields,3)
    output,stats,links,scales = [],[],[],[]
    for (dom,rate),g in labels.groupby(["domain","rate"]):
        t=g[g.split.eq("fit")&~g.same_issue].index.to_numpy()
        u=g[g.split.eq("development")].index.to_numpy()
        if not len(u):
            continue
        assert set(file_ix[t]).isdisjoint(set(file_ix[u]))
        assert len(set(file_ix[t]))>max(COUNTS)
        tmp=group_eval(fields,labels,t,u,descriptor,file_ix)
        for out,v in zip((output,stats,links,scales),tmp):
            out.extend(v)
        print(dom,rate,"fit windows and sources",len(t),len(set(file_ix[t])),
              "held windows and sources",len(u),len(set(file_ix[u])),flush=True)
    lead,geo=save(root,output,stats,links,scales,labels)
    rec=dict(code=digest(Path(__file__)),sources=source,dependencies=dependencies(),native_checkpoint=digest(CHECKPOINT),
             lead_rows=lead,orientation_rows=geo,target_and_simple_refit_poison_invariance=invariance,
             raw_files_disjoint=True,neighbors=list(COUNTS),new_native_calls=0,confirmation_opened=0)
    (root/"receipt.json").write_text(json.dumps(rec,indent=2)+"\n")
    print("Scored",lead,"physical leads and",geo,"predeclared orientation records.")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=OUT)
    main(parser.parse_args().out)
