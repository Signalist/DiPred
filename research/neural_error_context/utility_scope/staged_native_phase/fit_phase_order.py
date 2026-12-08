"""Train matched signed-phase controls at the identical frozen staged point."""

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from audit_coverage import write
from audit_exact_originals import draws, interval
from causal_transport import OUT as ORDERED, CausalHead, banks, fit
from context_data import SIGNED
from fit_block_state import SEEDS
from fit_continuous import STAGES, edges
from fit_crossed_queries import OUT as CROSSED, NATIVE_HISTORY
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest
from score_phase import pairs

HERE = Path(__file__).resolve().parent
OUT = HERE/"fit"
DIRECT = "causal_direct"
ARMS = ("reversed_local_norm","paired_reflection")
METRICS = ["mse","first","early5","late5","dynamic","mean_field","lag1","lag4","fluctuation","fluct_corr"]
AXES = (1,2,3,4)


def reflect_pairs(x):
    first,second = x.chunk(2,dim=2)
    total = first+second
    norm = total.square().sum(1,keepdim=True)
    parallel = (first*total).sum(1,keepdim=True)*total/norm.clamp_min(1e-40)
    reflected = torch.where(norm>1e-36,2*parallel-first,second)
    return torch.cat((reflected,total-reflected),2)


def reverse_dirs(x):
    reversed_time = x.flip((2,))
    norm = x.norm(dim=1,keepdim=True)
    denominator = reversed_time.norm(dim=1,keepdim=True)
    return torch.where(denominator>1e-18,reversed_time*norm/denominator.clamp_min(1e-18),-x)


@torch.no_grad()
def conditions(p):
    q = p.features.phase
    phase = q.phase[SIGNED]
    converted = phase.double().sinh()
    tables = []
    outcomes = {}
    for arm,fn in zip(ARMS,(reverse_dirs,reflect_pairs)):
        z = fn(converted)
        torch.testing.assert_close(z.norm(dim=1),converted.norm(dim=1),atol=2e-9,rtol=1e-8)
        if arm=="paired_reflection":
            torch.testing.assert_close(z.mean(2),converted.mean(2),atol=2e-9,rtol=1e-5)
        result = z.asinh().to(phase.dtype)
        new = replace(q,phase={**q.phase,SIGNED:result})
        candidate = replace(p,features=replace(p.features,phase=new))
        assert candidate.anchor is p.anchor and candidate.raw_difference is p.raw_difference
        assert candidate.features.phase.shared is q.shared and candidate.features.phase.support is q.support
        assert not torch.equal(result,phase)
        outcomes[arm] = candidate
        actual = result.double().sinh()*q.scale
        move = converted*q.scale
        summary = dict(rms=(actual-move).square().mean(AXES).sqrt(),
                       original_rms=move.square().mean(AXES).sqrt(),
                       max_point_norm_error=(actual.norm(dim=1)-move.norm(dim=1)).abs().flatten(1).max(1).values,
                       max_phase_mean_error=(actual.mean(2)-move.mean(2)).abs().flatten(1).max(1).values,
                       original_lag1=move.diff(dim=2).square().mean(AXES),
                       query_lag1=actual.diff(dim=2).square().mean(AXES),
                       original_lag4=(move[:,:,4:]-move[:,:,:-4]).square().mean(AXES),
                       query_lag4=(actual[:,:,4:]-actual[:,:,:-4]).square().mean(AXES))
        tables.append(pd.DataFrame({k:v.cpu().numpy() for k,v in summary.items()}).assign(arm=arm))
    return outcomes,pd.concat(tables,ignore_index=True)


def prepare():
    p,w,y,known,identity = banks()
    source,source_terms = conditions(p)
    packs = {}
    terms = []
    from build_relative_source import OUT as FOLDS

    trusted(FOLDS,"folds.csv.gz")
    roster = pd.read_csv(FOLDS/"folds.csv.gz")
    keys = ["domain","panel","file","origin","input_sha256"]
    terms.append(pd.concat([roster[keys].reset_index(drop=True),source_terms[source_terms.arm.eq(a)].reset_index(drop=True)],axis=1)
                 .assign(scope="source_fit") for a in ARMS)
    for rows,b,p in known:
        views,s = conditions(p)
        for a in ARMS:
            packs.setdefault(a,[]).append((rows,b,views[a]))
            terms.append(pd.concat((rows[keys].reset_index(drop=True),s[s.arm.eq(a)].reset_index(drop=True)),axis=1).assign(scope="opened"))
    result = pd.concat([*terms[0],*terms[1:]],ignore_index=True)
    result.to_csv(OUT/"input_invariants.csv.gz",index=False,compression=GZIP)
    spec = OUT/"definition.json"
    write(spec,dict(code=digest(Path(__file__)),protocol=digest(HERE/"PROTOCOL.md"),data=identity,
                    forecast_source=digest(ORDERED/"42"/"receipt.json"),only_signed_phase=True,
                    invariants=digest(OUT/"input_invariants.csv.gz")))
    return source,w,y,packs,digest(spec)


def run(seed,source,w,y,known,definition):
    root = OUT/str(seed)
    root.mkdir(exist_ok=True)
    schedule = SCHEDULE/str(seed)
    trusted(schedule,"draws.csv.gz")
    draw = pd.read_csv(schedule/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    spec = root/"definition.json"
    write(spec,dict(common=definition,seed=seed,draws=digest(schedule/"draws.csv.gz"),
                    ordered=digest(ORDERED/str(seed)/"receipt.json"),crossed=digest(CROSSED/str(seed)/"receipt.json")))
    raw, e, receipts = [], [], {}
    for arm in ARMS:
        folder = root/arm
        fit(folder,source[arm],y,w,draw,DIRECT,seed,digest(spec))
        receipts[arm] = digest(folder/"receipt.json")
        for step in STAGES:
            trusted(folder,f"step{step}.pt")
            net = CausalHead(source[arm].features.phase.shared.shape[1]).cuda().eval()
            net.load_state_dict(torch.load(folder/f"step{step}.pt",map_location="cpu",weights_only=True))
            with torch.inference_mode():
                for rows,b,p in known[arm]:
                    ids = torch.arange(len(rows),device=p.anchor.device)
                    v = torch.cat([net(p,g,DIRECT)[0].cpu() for g in ids.split(12)])
                    base = p.anchor.cpu()
                    assert torch.equal(v[:,:,0],base[:,:,0])
                    output_rows(raw,rows,arm,step,seed,v,b["y"],base)
                    e.extend(edges(rows,base,v,b["y"],arm,step,seed))
        print(seed,arm,"complete",flush=True)
    pd.DataFrame(raw).to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(e,ignore_index=True).to_csv(root/"edges.csv.gz",index=False,compression=GZIP)
    save(root,definition=digest(spec),fit=receipts,updates=len(ARMS)*len(draw),new_native_denoises=0,new_confirmation_opened=0)


def summarize(seeds,output):
    output.mkdir(exist_ok=True)
    native_history = NATIVE_HISTORY
    raw = []
    for seed in seeds:
        for folder,file in ((OUT/str(seed),"physical_leads.csv.gz"),
                            (ORDERED/str(seed),"causal_direct_physical.csv.gz"),
                            (CROSSED/str(seed),"physical_leads.csv.gz")):
            trusted(folder,file)
            p = pd.read_csv(folder/file,low_memory=False)
            raw.append(p[p.arm.isin((*ARMS,DIRECT,native_history))])
    full = pd.concat(raw,ignore_index=True)
    assert full.groupby(["input_sha256","arm","checkpoint","seed"]).lead.nunique().eq(20).all()
    labels = ["domain","panel","checkpoint","seed","arm","file"]
    t = points(full).assign(seed=lambda x:x.seed.astype(str)).groupby(labels)[METRICS].mean().reset_index()
    t = pd.concat((t,t.assign(seed="mean_seed").groupby(labels)[METRICS].mean().reset_index()),ignore_index=True)
    t.to_csv(output/"files.csv.gz",index=False,compression=GZIP)
    t.groupby(labels[:-1])[METRICS].mean().reset_index().to_csv(output/"absolute.csv",index=False)
    rng,book,exact = np.random.default_rng(450029),[],{}
    for (domain,panel,check,seed),p in t.groupby(labels[:4]):
        x = p.set_index(["arm","file"])
        first = x.xs(DIRECT,level="arm")
        for alt in (*ARMS,native_history):
            ref = x.xs(alt,level="arm")
            assert first.index.equals(ref.index)
            np.testing.assert_allclose(first["first"],ref["first"],atol=1e-10,rtol=2e-6)
            for name in METRICS[:-1]:
                v = pairs(first,ref,name,rng)
                if v and domain!="source" and seed=="mean_seed":
                    n=len(ref)
                    if n not in exact:
                        exact[n]=draws(n)
                    lo,hi=interval(first[name].to_numpy(),ref[name].to_numpy(),*exact[n])
                    v.update(group_lo=lo,group_hi=hi)
                if v:
                    book.append(dict(domain=domain,panel=panel,checkpoint=check,seed=seed,arm=DIRECT,
                                     reference=alt,metric=name,**v))
    contrasts = pd.DataFrame(book)
    contrasts.to_csv(output/"paired.csv",index=False)

    from analyze_alignment import render
    from PIL import Image

    previous = HERE.parent/"early_residual_transition"/"history_score"
    trusted(previous,"curves.csv")
    curve_keys = ["domain","panel","arm","lead"]
    c = full[(full.checkpoint.eq(480))&full.arm.ne(DIRECT)].groupby([*curve_keys,"file"]).mse.mean()
    c = c.groupby(level=curve_keys).mean().rename("mse").reset_index()
    ordered = full[full.checkpoint.eq(480)&full.arm.eq(DIRECT)].groupby([*curve_keys,"file"]).mse.mean()
    ordered = ordered.groupby(level=curve_keys).mean().rename("mse").reset_index()
    fixed = pd.read_csv(previous/"curves.csv").query('arm in ["native","simple_refit","signed_selector","history_staged"]')
    c = pd.concat((c,ordered,fixed),ignore_index=True)
    c.to_csv(output/"curves.csv",index=False)
    display = {DIRECT:"Staged / ordered phase", "native":"Native DiPred", "simple_refit":"SimpleRes",
               "signed_selector":"Frozen selector","history_staged":"History-only staged",
               native_history:"Staged / history query",ARMS[0]:"Reversed phase, matched norms",
               ARMS[1]:"Paired reflection, matched norms and mean"}
    for (d,p),z in c.groupby(curve_keys[:2]):
        if d=="source":
            continue
        wide=z.pivot(index="lead",columns="arm",values="mse")
        assert wide.index.to_list()==list(range(1,21))
        render(wide,{a:v for a,v in display.items() if a in wide},output/f"{d}_{p}")
    for file in output.glob("*.png"):
        assert Image.open(file).size==(1500,600)
    save(output,code=digest(Path(__file__)),seeds=seeds,
         fits={s:digest(OUT/str(s)/"receipt.json") for s in seeds},new_native_denoises=0,new_confirmation_opened=0)
    print(contrasts.query('domain!="source" and seed=="mean_seed" and checkpoint==480 and metric in ["mse","lag1","lag4","dynamic"]')
          [["panel","reference","metric","effect_pct","group_lo","group_hi"]].round(4).to_string(index=False))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",type=int,choices=SEEDS,nargs="+",default=[42])
    parser.add_argument("--score-only",action="store_true")
    parser.add_argument("--output",type=Path,default=HERE/"screen")
    a = parser.parse_args()
    setup()
    OUT.mkdir(exist_ok=True)
    if not a.score_only:
        common=prepare()
        for seed in a.seeds:
            run(seed,*common)
    summarize(a.seeds,a.output)
