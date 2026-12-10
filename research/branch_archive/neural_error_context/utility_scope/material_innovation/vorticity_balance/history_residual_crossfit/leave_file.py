"""Cross-fit the history anchor with the smallest possible original-file exclusion."""
import pandas as pd
import torch

from acquire import save
from acquire_poitiers import CACHE, sha_file, write
from crossfit_readout import LOCK, ROOT, STEPS, fit, query_inputs, readout, score_rows, source_panel
from episode_data import Support
from load_signal import measured_fold, source_provenance
from nested_history import FILES, RUNS, fit_stage, prepare
from ridge_data import FOLDS
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from scale_screen import Readout, binding
from score_external import GZIP, METRICS
from train_prefix import configure
from train_ridge import Residual, schedule

OUT=ROOT/"leave_file"
SPEC=OUT/"mapping.json"
SEED=42
MODES=("native","zero")
ARMS=("crossfit","matched_seen")


def swap_order(rows):
    grouped={}
    for r in rows:
        grouped.setdefault(int(r["group"]),set()).add(r["file"])
    cycles=[sorted(v) for _,v in sorted(grouped.items()) if len(v)>1]
    singles=sorted(single for v in grouped.values() if len(v)==1 for single in v)
    swap={x:names[(j+1)%len(names)] for names in cycles for j,x in enumerate(names)}
    if len(singles)>1:
        swap.update({x:singles[(j+1)%len(singles)] for j,x in enumerate(singles)})
    elif singles:
        solo=singles[0]
        group={r["file"]: int(r["group"]) for r in rows}
        neighbor=min(swap,key=lambda k:(abs(group[k]-group[solo]),k))
        swap[solo],swap[neighbor]=swap[neighbor],solo
    files={row["file"] for row in rows}
    assert set(swap)==set(swap.values())==files
    assert all(f!=v for f,v in swap.items())
    return swap


def init(rows):
    choices=[]
    for f,excluded in enumerate(FOLDS):
        src=[j for j,r in enumerate(rows) if int(r["group"]) not in excluded]
        source=[rows[j] for j in src]
        match=swap_order(source)
        mapping={file:[j for j in src if rows[j]["file"]==file] for file in match}
        assert all(len(a)==4 for a in mapping.values())
        choices.append(dict(fold=f,outer_groups=list(excluded),indices=src,omit_control=match,source_files=mapping))
    desc=dict(code=sha_file(__file__),source=source_provenance(),original_design=sha_file(FILES),
              protocol=sha_file(ROOT/"FILE_EXCLUSION.md"),corrector_lock=sha_file(LOCK),
              seed=SEED,folds=choices,native_calls=0)
    if SPEC.exists():
        assert read_json(SPEC)==desc
    else:
        write(SPEC,desc)
    return choices


def train_bank(blob,target,frozen,registrations):
    h,q1,q2,y=prepare(blob,target)
    results={}
    receipts={}
    exposures=[]
    for record in registrations:
        f=record["fold"]
        src=record["indices"]
        seen=record["source_files"]
        match=record["omit_control"]
        arrays={}
        order=schedule(list(range(len(src)-4)),SEED)
        for file in sorted(seen):
            remain=[j for j in src if j not in seen[file]]
            assert len(remain)==len(src)-4
            assert {blob["rows"][j]["file"] for j in remain}==set(seen)-{file}
            coords=RUNS/f"leave_file_{f}_{file}"
            first=fit_stage(Residual,q1[remain],h[remain],y[remain],order,coords/"first")
            with torch.no_grad():
                root=h[src]+first(q1[src])
            use={j:k for k,j in enumerate(src)}
            keep=[use[j] for j in remain]
            second=fit_stage(Readout,q2[remain],root[keep],y[remain],order,coords/"second")
            with torch.no_grad():
                arrays[file]=(root+second(q2[src])).cpu()
            receipts[str(coords.name)]={k:sha_file(coords/k/"receipt.json") for k in ("first","second")}
            print(f,file,"leave-file anchors fit",flush=True)
        outer=measured_fold(blob,target,frozen,f,SEED,True,"fit")
        assert outer.rows==[blob["rows"][j] for j in src]
        anchors={arm:torch.empty_like(outer.anchor.cpu()) for arm in ARMS}
        covered=[]
        for file,idx in seen.items():
            chosen=[src.index(j) for j in idx]
            covered.extend(chosen)
            anchors["crossfit"][chosen]=arrays[file][chosen]
            anchors["matched_seen"][chosen]=arrays[match[file]][chosen]
        assert sorted(covered)==list(range(len(src)))
        for arm in ARMS:
            error=(anchors[arm]-outer.target.cpu()).double()
            dynamic=error-error.mean(2,keepdim=True)
            for z,a,b in zip(outer.rows,error.square().mean((1,2,3,4)).tolist(),
                             dynamic.square().mean((1,2,3,4)).tolist()):
                exposures.append(dict(outer=f,file=z["file"],group=z["group"],boundary=z["boundary"],
                                      rate=z["rate"],arm=arm,mse=a,dynamic=b))
        results[f]=dict(rows=outer.rows,centers=anchors)
    dst=CACHE/f"dipred-file-omission-{sha_file(SPEC)[:19]}.pt"
    save(results,dst)
    out=OUT/"anchor_errors.csv"
    pd.DataFrame(exposures).to_csv(out,index=False)
    write(OUT/"anchor_issue.json",dict(mapping=sha_file(SPEC),tensor=sha_file(dst),
         errors=sha_file(out),records=receipts,models=2*len(receipts),updates=640*len(receipts),
         no_outer_target_training=True,new_denoises=0))
    return results


def path(fold, version, mode):
    return OUT/f"corrector_{fold}_{version}_{mode}"


def fit_correctors(panel,fold):
    a,b,records,(ak,av),(bk,bv)=panel
    order=schedule(list(range(len(a.rows))),SEED)
    for arm in ARMS:
        for mode in MODES:
            q=query_inputs(a,records[arm],ak,av,mode)
            fit(q,records[arm],a.target,order,path(fold,arm,mode),SEED)
    leads=[]
    for step in STEPS:
        predictions={f"{a}_{m}":readout(query_inputs(b,b.anchor,bk,bv,m),b.anchor,path(fold,a,m),step)
                     for a in ARMS for m in MODES}
        predictions.update(frozen_history=b.anchor.cpu())
        predictions.update({k:v.cpu() for k,v in b.competitors.items()})
        predictions["native"]=b.native.cpu()
        leads.extend(score_rows(b,predictions,SEED,step))
    return leads


def summary(frame):
    pairs=(("crossfit_native","crossfit_zero"),("matched_seen_native","matched_seen_zero"),
           ("crossfit_native","matched_seen_native"),("crossfit_zero","matched_seen_zero"),
           ("crossfit_native","frozen_history"),("matched_seen_native","frozen_history"),
           ("crossfit_native","ordinary_ridge"),("crossfit_native","simple_refit"))
    result=[]
    for rate,select in ((0,frame),*frame.groupby("rate")):
        for step,data in select.groupby("checkpoint"):
            for m in METRICS:
                table=data.groupby(["group","file","arm"])[m].mean().unstack()
                assert len(table)==16
                for a,b in pairs:
                    result.append(dict(rate=rate,checkpoint=step,metric=m,arm=a,reference=b,**boot(table[[a,b]],gain)))
                fields=["crossfit_native","crossfit_zero","matched_seen_native","matched_seen_zero"]
                out=boot(table[fields],lambda v: gain(v[...,:2])-gain(v[...,2:]))
                del out["candidate_mse"],out["reference_mse"]
                result.append(dict(rate=rate,checkpoint=step,metric=m,arm="native_interaction",
                                   reference="matched_seen",**out))
    return pd.DataFrame(result)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    blob,y,frozen=binding()
    plan=init(blob["rows"])
    registered=train_bank(blob,y,frozen,plan)
    helper=Support()
    leads=[]
    for f in range(len(FOLDS)):
        leads+=fit_correctors(source_panel(blob,y,frozen,registered,helper,f),f)
        print(f,"leave-file correctors fit",flush=True)
    raw=pd.DataFrame(leads)
    key=["file","origin","rate","arm","checkpoint"]
    assert not raw.duplicated([*key,"lead"]).any() and raw.groupby(key).lead.nunique().eq(20).all()
    raw=raw.assign(first=raw.mse.where(raw.lead.eq(1)),early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    out=summary(raw)
    out.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(mapping=sha_file(SPEC),anchor_issue=sha_file(OUT/"anchor_issue.json"),
         weights={path(f,v,m).name:sha_file(path(f,v,m)/"receipt.json") for f in range(len(FOLDS)) for v in ARMS for m in MODES},
         rows=len(raw),products={p.name:sha_file(p) for p in OUT.glob("*.csv*")}))
    print(out.query('rate==0 and checkpoint==320 and metric=="mse"')
          [["arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__=="__main__":
    main()
