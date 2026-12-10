"""Retrain the ordered versus reflected continuation at matched source clocks."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from assembled_packets import load_common
from audit_coverage import write
from audit_exact_originals import draws, interval
from build_relative_source import OUT as SOURCE
from causal_transport import fit
from episode_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from history_basis import XOnlyCenter
from infer_staged_phase import pack
from kinematics_data import digest
from revision_data import Context
from score_phase import pairs

from fit_coverage import BASE, DIRECT, OUT as INITIAL, SEED, STAGES, evaluate, frozen_inputs, load_head, union
from repeat_coverage import CONTROL, OUT as FITTED, reflected
from repeat_inputs import OUT as INPUT_REP, saved_schedule
from score_coverage import METRICS
from score_replication import GROUPS, SEEDS, file_metrics, final_mean, load, stages

from issue_clock import OUT as CACHE, load_clock

HERE = Path(__file__).resolve().parent
OUT = HERE / "training_clock"
RATES = (1, 2)
ORDER = {k: f"clock{k}_ordered" for k in RATES}
MIRROR = {k: f"clock{k}_reflected" for k in RATES}
ACTUAL = "new_domain"
REFLECTED = "new_reflected_phase"
KEYS = ["file", "raw_boundary"]


def matched_source():
    p, y, w, saved, held, opened, identity = load_common(INITIAL)
    trusted(SOURCE,"folds.csv.gz")
    trusted(INITIAL,"selected_source.csv")
    old = pd.read_csv(SOURCE/"folds.csv.gz",low_memory=False)
    added = pd.read_csv(INITIAL/"selected_source.csv",low_memory=False)
    table = pd.concat((old,added),ignore_index=True)
    assert len(table)==len(y)
    rows, fields = load_clock()
    rows = rows.assign(domain="numerical_cylinder", panel="common_clock_source")
    torch.manual_seed(SEED)
    h, context, aux = XOnlyCenter(), Context(), Support()
    assert h.issue.native is None
    features = frozen_inputs({k:v for k,v in fields.items() if k!="y"},context,h,aux)
    extra = pack(rows,features)
    tube = union(p,extra)
    target = torch.cat((y,fields["y"].to(y.device)))
    cyl = table[(table.domain=="numerical_cylinder") & (table.panel=="additional_source")].copy()
    assert (cyl.groupby("file").size()==4).all() and len(cyl)==16
    cyl["boundary_rank"] = (cyl.groupby("file").origin.rank(method="dense")-1).astype(int)
    assert not cyl.duplicated(["file","boundary_rank"]).any()
    clock_index = rows.reset_index().set_index(["file", "boundary_rank", "rate"])["index"]
    lookup = {k: clock_index.xs(k, level="rate").loc[list(zip(cyl.file,cyl.boundary_rank))].to_numpy()+len(y)
              for k in RATES}
    assert np.array_equal(np.sort(np.concatenate(list(lookup.values()))),np.arange(len(y),len(target)))
    assert torch.equal(w[cyl.index.to_numpy()],w[cyl.index[0]].expand(len(cyl)))
    scale = torch.cat((w,w[cyl.index[0]].expand(len(rows))))
    return tube,target,scale,saved,held,opened,identity,table,rows,cyl,lookup


def source_schedules(seed, ref, table, rows, cyl, lookup, w, out):
    parent = INITIAL if seed==SEED else FITTED/str(seed)
    if seed == SEED:
        original = ref["new_domain"]
        trusted(parent,"new_domain_schedule.csv.gz")
        source_sha = digest(parent/"new_domain_schedule.csv.gz")
    else:
        original,source_sha = saved_schedule(parent,table)
    mask = np.isin(original,cyl.index.to_numpy())
    n = int(mask.sum())
    assert n > 200 and ((mask.sum(1)==0)|(mask.sum(1)==1)).all()
    substitutions = pd.DataFrame(dict(step=np.where(mask)[0]+1,slot=np.where(mask)[1],
                                      previous_idx=original[mask]))
    roster = cyl.reset_index().rename(columns={"index":"previous_idx"})
    note = substitutions.merge(roster[["previous_idx","file","boundary_rank","origin","input_sha256"]],
                               on="previous_idx",how="left",validate="many_to_one",sort=False)
    assert note[["step","slot"]].equals(substitutions[["step","slot"]])
    original_index = pd.Index(cyl.index).get_indexer(original[mask])
    assert min(original_index)>=0
    results = {}
    for rate, positions in lookup.items():
        schedule = original.copy()
        schedule[mask] = positions[original_index]
        assert np.array_equal(schedule[~mask],original[~mask]) and torch.equal(w[schedule],w[original])
        updated = rows.iloc[schedule[mask]-len(table)]
        assert np.array_equal(updated.file,note.file) and np.array_equal(updated.boundary_rank,note.boundary_rank)
        for col in ("origin","input_sha256","target_sha256","raw_boundary"):
            note[f"rate{rate}_{col}"] = updated[col].to_numpy()
        results[rate]=schedule
    assert note.rate1_raw_boundary.equals(note.rate2_raw_boundary)
    note.to_csv(out/"substitutions.csv",index=False)
    return results,source_sha,n


def cylinder_book(opened):
    selected = [(r,b,p) for r,b,p in opened if r.domain.eq("numerical_cylinder").all()]
    assert len(selected)==1
    r,b,p = selected[0]
    r = r.reset_index(drop=True)
    views = {k:r[r.rate.eq(k)].set_index(KEYS).sort_index() for k in RATES}
    fine = r[r.rate.eq(1)].reset_index().set_index(KEYS).sort_index()["index"].to_numpy()
    coarse = r[r.rate.eq(2)].reset_index().set_index(KEYS).sort_index()["index"].to_numpy()
    assert len(fine)==len(coarse)==30 and views[1].index.equals(views[2].index)
    assert (views[2].dt == 2*views[1].dt).all()
    assert torch.equal(p.features.x[fine,:,-1].cpu(),p.features.x[coarse,:,-1].cpu())
    assert torch.equal(b["y"][fine,:,1::2], b["y"][coarse,:,:10])
    return r,b,p,views[1].index.to_frame(index=False),fine,coarse


@torch.inference_mode()
def common_windows(book, folder, name, seed, stage, result):
    r,b,p,keys,fine,coarse = book
    if folder is None:
        forecast = p.anchor.cpu()
    else:
        net = load_head(p,folder,stage)
        ids = torch.arange(len(r),device=p.anchor.device)
        forecast = torch.cat([net(p,ix,DIRECT)[0].cpu() for ix in ids.split(12)])
    assert torch.equal(forecast[:,:,0],p.anchor.cpu()[:,:,0])
    for rate, index, select in ((1,fine,slice(1,20,2)),(2,coarse,slice(0,10))):
        errors = (forecast[index]-b["y"][index])[:,:,select]
        mse = errors.square().mean((1,3,4)).numpy()
        lag = errors.diff(dim=2).square().mean((1,3,4)).numpy()
        window = errors.mean(2,keepdim=True)
        dynamic = (errors-window).square().mean((1,3,4)).numpy()
        mean = window.square().mean((1,2,3,4)).numpy()
        dt = r.dt.iloc[fine].to_numpy()*2
        for j in range(10):
            result.append(keys.assign(rate=rate,arm=name,seed=seed,checkpoint=stage,common_lead=j+1,
                                      frame_lead=(j+1)*(2 if rate==1 else 1),physical_tau=(j+1)*dt,
                                      mse=mse[:,j],common_lag=np.nan if j==0 else lag[:,j-1],
                                      common_dynamic=dynamic[:,j],common_mean_field=mean))


def run(seed, data, reflected_source, alt_held, alt_opened, books):
    p,y,w,ref,held,opened,stamp,table,rows,cyl,lookup=data
    out=OUT/str(seed)
    out.mkdir(exist_ok=True)
    schedule,source_sha,n=source_schedules(seed,ref,table,rows,cyl,lookup,w,out)
    spec=out/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),seed=seed,
                    source=stamp,clock_cache=digest(CACHE/"receipt.json"),wide_draw=source_sha,
                    substitutions=digest(out/"substitutions.csv"),new_slots=n,
                    fixed_first=True,fixed_loss_scales=True))
    frames, transitions, scores, fit_ids = [], [], [], {}
    for rate in RATES:
        for name, src, a, b, book in ((ORDER[rate],p,held,opened,books[0]),
                                      (MIRROR[rate],reflected_source,alt_held,alt_opened,books[1])):
            folder=out/name
            fit(folder,src,y,w,schedule[rate],DIRECT,seed,digest(spec))
            evaluate(name,src,folder,a,b,seed,frames,transitions)
            for stage in STAGES:
                common_windows(book,folder,name,seed,stage,scores)
            fit_ids[name]=digest(folder/"receipt.json")
            print(seed,name,n,"replacements",flush=True)
    wide=(INITIAL if seed==SEED else FITTED/str(seed))/"new_domain"
    reflected_wide=(CONTROL if seed==SEED else INPUT_REP/str(seed))/"new_reflected_phase"
    for stage in STAGES:
        for name,folder,book in [(ACTUAL,wide,books[0]),(REFLECTED,reflected_wide,books[1]),(BASE,None,books[0])]:
            common_windows(book,folder,name,seed,stage,scores)
    pd.DataFrame(frames).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(transitions,ignore_index=True).to_csv(out/"edges.csv.gz",index=False,compression=GZIP)
    pd.concat(scores,ignore_index=True).to_csv(out/"common_physical_leads.csv.gz",index=False,compression=GZIP)
    save(out,definition=digest(spec),fits=fit_ids,seed=seed,updates=1920,new_native_denoises=0,new_confirmation_opened=0)


def common_scores(raw, seeds):
    measures=["mse","common_lag","common_dynamic","common_mean_field"]
    files=raw.groupby(["checkpoint","rate","arm","seed","file"])[measures].mean().reset_index()
    mixed=files.groupby(["checkpoint","rate","arm","file"])[measures].mean().reset_index().assign(seed="mean_seed")
    data=pd.concat((files.assign(seed=lambda v:v.seed.astype(str)),mixed),ignore_index=True)
    data.to_csv(OUT/"common_files.csv",index=False)
    out, next_rng, exact = [],np.random.default_rng(110543),{}
    for (step,rate,seed),p in data.groupby(["checkpoint","rate","seed"]):
        by={arm:g.set_index("file").sort_index() for arm,g in p.groupby("arm")}
        for arm,reference in comparisons():
            a,b=by[arm],by[reference]
            assert a.index.equals(b.index)
            for metric in measures:
                result=pairs(a,b,metric,next_rng)
                if seed=="mean_seed":
                    n=len(a)
                    if n not in exact:
                        exact[n]=draws(n)
                    result["group_lo"],result["group_hi"]=interval(a[metric].to_numpy(),b[metric].to_numpy(),*exact[n])
                out.append(dict(checkpoint=step,rate=rate,seed=seed,arm=arm,reference=reference,metric=metric,**result))
    pd.DataFrame(out).to_csv(OUT/"common_paired.csv",index=False)
    raw.groupby(["checkpoint","rate","arm","seed","file","common_lead","physical_tau"])[measures].mean().reset_index().to_csv(
        OUT/"common_curve_files.csv.gz",index=False,compression=GZIP)


def comparisons():
    return [(ORDER[1],ORDER[2]),(MIRROR[1],MIRROR[2]),(ORDER[1],MIRROR[1]),(ORDER[2],MIRROR[2]),
            (ORDER[1],ACTUAL),(ORDER[2],ACTUAL),(ORDER[1],BASE),(ORDER[2],BASE),
            (MIRROR[1],REFLECTED),(MIRROR[2],REFLECTED),(ACTUAL,REFLECTED),(ACTUAL,BASE)]


def summarize(seeds):
    physical, clock = [], []
    for seed in seeds:
        source = INITIAL if seed == SEED else FITTED / str(seed)
        input_check = CONTROL if seed == SEED else INPUT_REP / str(seed)
        root = OUT/str(seed)
        physical.extend((load(root),load(source),load(input_check)))
        trusted(root,"common_physical_leads.csv.gz")
        clock.append(pd.read_csv(root/"common_physical_leads.csv.gz"))
    source=pd.concat(physical,ignore_index=True)
    keep=(ACTUAL,REFLECTED,BASE,*ORDER.values(),*MIRROR.values())
    raw=source[source.arm.isin(keep)]
    f=file_metrics(raw)
    aggregate=final_mean(f,seeds)
    data=pd.concat((f.assign(seed=lambda z:z.seed.astype(str)),aggregate),ignore_index=True)
    data.to_csv(OUT/"files.csv.gz",index=False,compression=GZIP)
    data.groupby([*GROUPS[:5],"seed"])[METRICS].mean().reset_index().to_csv(OUT/"absolute.csv",index=False)
    ref=(ACTUAL,REFLECTED,BASE,*ORDER.values(),*MIRROR.values())
    result=stages(data,ref,ref,"paired_all.csv",output=OUT)
    selection=pd.MultiIndex.from_tuples(comparisons())
    mask=pd.MultiIndex.from_frame(result[["arm","reference"]]).isin(selection)
    result=result[mask]
    result.to_csv(OUT/"paired.csv",index=False)
    common_scores(pd.concat(clock,ignore_index=True),seeds)
    save(OUT,code=digest(Path(__file__)),seeds=list(seeds),updates=1920*len(seeds),
         seed_runs={str(j):digest(OUT/str(j)/"receipt.json") for j in seeds},
         new_native_denoises=0,new_confirmation_opened=0)
    print(result.query('domain=="numerical_cylinder" and checkpoint==480 and seed=="mean_seed" and metric=="mse"')[
          ["rate","arm","reference","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


def main():
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument("--seeds",nargs="+",type=int,choices=SEEDS,default=[SEED])
    args=opt.parse_args()
    seeds=tuple(dict.fromkeys(args.seeds))
    setup()
    OUT.mkdir(exist_ok=True)
    data=matched_source()
    p,_,_,_,held,opened,*_=data
    alt_held=[(r,b,reflected(q)) for r,b,q in held]
    alt_opened=[(r,b,reflected(q)) for r,b,q in opened]
    books=(cylinder_book(opened),cylinder_book(alt_opened))
    alt=reflected(p)
    for seed in seeds:
        run(seed,data,alt,alt_held,alt_opened,books)
    summarize(seeds)


if __name__=="__main__":
    main()
