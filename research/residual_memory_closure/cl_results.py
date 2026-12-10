"""Consolidate the experiment into one long-form CSV with optional XZ sharding."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import subprocess
import contextlib
import csv
import gzip
import hashlib
import io
import json
import lzma
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from .cl_campaign import LOCK, PROBE, DIRECTIONS
from .cl_evaluate import EVAL
from .cl_source import CACHE
from .cl_train import RESULTS
from .common import OUT

COLUMNS = ("experiment_id method contrastive_type input_features cl_enabled cl_weight intra_cl_enabled "
           "inter_cl_enabled random_cl_enabled seed checkpoint split task geometry trajectory_id "
           "reynolds_number start_frame window_id lead channel metric value reference_method parameter_count "
           "training_time inference_time diagnostic stage fold segment matrix_row matrix_col training_step "
           "field_x field_y field_type prediction_horizon").split()
MATCH_METRICS = ("physical_mse", "mean_mse", "dynamic_mse", "dynamic_phase", "phase_alignment_error",
                 "fluctuation_ratio")
REP_METRICS = ("gram_mse","effective_rank")


def columns(eid, cfg, checkpoint):
    a = cfg["arm"]
    return dict(experiment_id=eid,method=a["method"],contrastive_type=a.get("variant"),
                input_features=a.get("features"),cl_enabled=int(bool(a["weight"])),cl_weight=a["weight"],
                intra_cl_enabled=int(a.get("intra",False)),inter_cl_enabled=int(a.get("inter",False)),
                random_cl_enabled=int(a.get("random",False)),seed=cfg["seed"],checkpoint=("models/contrastive-"+checkpoint if checkpoint else None),
                parameter_count=cfg["parameter_count"],training_time=cfg.get("training_time"),
                stage=cfg["stage"],fold=cfg.get("held_out"),reference_method="matched No-CL" if a["weight"] else None)


def origin(row, role):
    f = row["file"]
    return dict(split={"calibration":"source_calibration","test":"historical_test",
                      "cylinder":"historical_cross_geometry","fit":"held_out_source_Re"}[role],
                geometry="controlled_cylinder" if role=="cylinder" else "airfoil",trajectory_id=f,
                reynolds_number=int(re.match(r"[0-9]+",f).group()),start_frame=row["start"])


def write_value(write, info, metric, value, **extra):
    v = float(value)
    if not math.isfinite(v):
        raise ValueError((info, metric, v))
    write({**info,**extra,"metric":metric,"value":v})


def confidence(a,b,seed=2026):
    # Collapse origins and seeds within each physical trajectory before resampling.
    keys = sorted(a.keys() & b.keys())
    x = np.array([np.mean(a[k]) for k in keys],dtype=float)
    y = np.array([np.mean(b[k]) for k in keys],dtype=float)
    if not len(x) or np.any(x <= 0):
        raise ValueError(keys)
    rng = np.random.default_rng(seed)
    ids = rng.integers(len(x),size=(10000,len(x)))
    boots = 100 * (1 - y[ids].mean(1) / x[ids].mean(1))
    return (100 * (1-y.mean()/x.mean()), *np.quantile(boots,[.025,.975]), len(keys))


def make_rows(write):
    indexed = defaultdict(lambda: defaultdict(list))
    configs = {}
    checkpoints=[(cp,"") for cp in sorted(RESULTS.glob("*.pt"))]
    checkpoints.extend((cp,"superseded") for cp in sorted((CACHE/"superseded").glob("*.pt")))
    checkpoints.extend((cp,"legacy-feature") for cp in sorted((CACHE/"legacy-feature"/"runs").glob("*.pt")))
    for cp,pilot in checkpoints:
        cfg = torch.load(cp,map_location="cpu")["config"]
        eid = (pilot+"-" if pilot else "")+cp.stem
        if pilot:
            cfg=dict(cfg,stage=pilot)
        configs[eid] = cfg
        hdr = columns(eid,cfg,eid+".pt")
        for k in ("backbone_calls","training_parameter_count","steps"):
            if k in cfg:
                write_value(write,hdr,k,cfg[k],split="training")
        with cp.with_suffix(".csv").open() as f:
            for r in csv.DictReader(f):
                for k,v in r.items():
                    if k!="training_step" and v:
                        write_value(write,hdr,k,v,split="training",training_step=int(r["training_step"]))
    for p in sorted(CACHE.glob("*-B-*.pt")):
        frozen=torch.load(p,map_location="cpu")
        hdr=dict(experiment_id="source-cache-"+p.stem,method="episode_plain",
                 seed=frozen["seed"],task="B",stage="source-cache",split=frozen["source"],prediction_horizon=180)
        hdr["method"]=frozen.get("policy","historical episode_plain")
        write_value(write,hdr,"backbone_batch_calls",frozen["batches"])
        write_value(write,hdr,"frozen_training_episodes",len(frozen["meta"]))
        del frozen
    def calibration_rows(v,eid,split):
        hdr=columns(eid,configs[eid],eid+".pt")
        for record in v["by_origin"]:
            meta=origin(record,"calibration")
            meta["split"]=split
            for k,m in zip(v["metrics"],record["values"]):
                write_value(write,hdr,k,m,**meta,task="B",segment="1-180",prediction_horizon=180)
    for calibration in (PROBE,CACHE/"screen-calibration.pt"):
        if calibration.is_file():
            for eid,v in torch.load(calibration,map_location="cpu").items():
                calibration_rows(v,eid,"source_calibration_screen")
    for p in sorted((CACHE/"legacy-feature"/"shared-screen-scores").glob("*.pt")):
        calibration_rows(torch.load(p,map_location="cpu"),"legacy-feature-"+p.stem,"source_calibration_screen")
    for p in sorted((CACHE/"spacetime").glob("st-coarse-*-cal.pt")):
        calibration_rows(torch.load(p,map_location="cpu"),p.stem[:-4],"source_calibration_coarse")
    scale=CACHE/"gram-scale-diagnostic.json"
    if scale.is_file():
        for row in json.loads(scale.read_text()):
            h=dict(row)
            value=h.pop("value")
            metric=h.pop("metric")
            write_value(write,h,metric,value)

    def split_name(meta):
        return (meta["experiment"],meta["task"],meta["diagnostic"])

    def probe_rows(e):
        xs, ys = [], []
        for batch in e["results"]:
            if batch["probe"] is None:
                return None, None
            x,y = batch["probe"]
            xs.append(x.double().numpy())
            ys.append(y.double().numpy())
        return np.concatenate(xs), np.concatenate(ys)

    probes = {}
    for p in sorted(EVAL.glob("*-calibration-*-legal.pt")):
        e = torch.load(p,map_location="cpu")
        x,y = probe_rows(e)
        if x is None:
            continue
        x,y=x.reshape(-1,x.shape[-1]),y.reshape(-1,y.shape[-1])
        mean=x.mean(0)
        offset=y.mean(0)
        xs=x-mean
        g=xs.T@xs
        scale=max(float(np.trace(g)/len(g)),1e-10)
        beta=np.linalg.solve(g+np.eye(len(g))*.01*scale,xs.T@(y-offset))
        probes[split_name(e)]=(mean,offset,beta)
    predictions=[(p,False) for p in sorted(EVAL.glob("*.pt"))]
    predictions.extend((p,True) for p in sorted((CACHE/"legacy-feature"/"evaluations").glob("*.pt")))
    for p,legacy in predictions:
        e = torch.load(p,map_location="cpu")
        cfg = e["config"]
        if legacy:
            cfg=e["config"]=dict(cfg,stage="legacy-feature")
            e["experiment"]="legacy-feature-"+e["experiment"]
            e["checkpoint"]="legacy-feature-"+e["checkpoint"]
        hdr = columns(e["experiment"],cfg,e["checkpoint"])
        role,task = e["role"],e["task"]
        horizon=e.get("leads",20 if task=="A" else 180)
        hdr.update(task=task,diagnostic=e["diagnostic"],prediction_horizon=horizon)
        reference = "Backbone" if cfg["arm"]["method"]=="Backbone" else "SimpleRes"
        if e["diagnostic"]=="legal":
            configs[e["experiment"]]=cfg
        write_value(write,hdr,"evaluation_backbone_batch_calls",e["backbone_calls"],split=role)
        if task in ("B","C"):
            per_file=defaultdict(list)
            for batch in e["results"]:
                for i,meta in enumerate(batch["meta"]):
                    per_file[meta["file"]].append(float(batch["segments"][f"1-{horizon}"]["physical_mse"][i].mean()))
            write_value(write,hdr,"worst_trajectory_mse",max(np.mean(v) for v in per_file.values()),split=role)
        for batch_id, batch in enumerate(e["results"]):
            probe = probes.get(split_name(e))
            if probe is not None and role in ("test","cylinder") and batch["probe"] is not None:
                mean,offset,beta=probe
                x,y=batch["probe"]
                prediction=(x.double().numpy()-mean)@beta+offset
                y=y.double().numpy()
                probe_mse=((prediction-y)**2).mean(-1)
                probe_baseline=((y-offset)**2).mean(-1)
            else:
                probe_mse=None
            for i, meta in enumerate(batch["meta"]):
                item = dict(hdr,**origin(meta,role))
                if probe_mse is not None:
                    for j,(error,constant) in enumerate(zip(probe_mse[i],probe_baseline[i])):
                        write_value(write,item,"source_ridge_probe_mse",error,window_id=j+1)
                        write_value(write,item,"source_constant_probe_mse",constant,window_id=j+1)
                    if e["diagnostic"]=="legal":
                        indexed[e["experiment"],role,task,horizon,f"1-{horizon}","source_ridge_probe_mse"][meta["file"]].append(float(probe_mse[i].mean()))
                for j, metrics in batch["frame"].items():
                    for key,a in metrics.items():
                        for ch,label in enumerate(("u","v")):
                            for t,x in enumerate(a[i,ch].tolist()):
                                if key=="increment_mse" and j==0 and t==0:
                                    continue
                                write_value(write,item,key,x,window_id=j+1,lead=j*20+t+1,channel=label,
                                    **({"reference_method":reference} if key=="residual_reduction" else {}))
                if e["diagnostic"]=="legal":
                    for key in REP_METRICS:
                        values=[float(m[key][i]) for m in batch["window"].values() if key in m]
                        if values:
                            indexed[e["experiment"],role,task,horizon,f"1-{horizon}",key][meta["file"]].append(float(np.mean(values)))
                all_windows=torch.stack([m["physical_mse"][i] for m in batch["window"].values()])
                for channel,value in zip(("u","v"),all_windows.max(dim=0).values):
                    write_value(write,item,"worst_window_mse",value,channel=channel)
                for j, metrics in batch["window"].items():
                    for key,a in metrics.items():
                        opts = dict(window_id=j+1,inference_time=float(metrics["inference_seconds"][i,0]))
                        if key=="residual_reduction":
                            opts["reference_method"]=reference
                        if a.ndim==1:
                            write_value(write,item,key,a[i],**opts)
                        else:
                            for ch,label in enumerate(("u","v")):
                                write_value(write,item,key,a[i,ch],channel=label,**opts)
                for segment,metrics in batch["segments"].items():
                    for key,a in metrics.items():
                        for ch,label in enumerate(("u","v")):
                            write_value(write,item,key,a[i,ch],segment=segment,channel=label,
                                **({"reference_method":reference} if key=="residual_reduction" else {}))
                        if key in MATCH_METRICS and e["diagnostic"]=="legal":
                            indexed[e["experiment"],role,task,horizon,segment,key][meta["file"]].append(float(a[i].mean()))
                # Two exact 20x20 Gram matrices on the fixed first panel trajectory.
                if i==0:
                    for j,g,l in batch["mats"]:
                        for name, a in [("latent_gram",g),("target_gram",l)]:
                            for rc,num in np.ndenumerate(a.numpy()):
                                write_value(write,item,name,num,window_id=j+1,matrix_row=rc[0]+1,matrix_col=rc[1]+1)
            # Keep a common first-origin snapshot for the primary geometry and task.
            if batch_id==0 and role=="test" and cfg["seed"]==42 and task=="B" and e["diagnostic"]=="legal" and not hdr["random_cl_enabled"]:
                item=dict(hdr,**origin(batch["meta"][0],role))
                for field,a in batch["fields"].items():
                    for (ch,y,x),v in np.ndenumerate(a.numpy()):
                        write_value(write,item,"field_velocity",v,lead=horizon,channel=("u","v")[ch],field_type=field,field_x=x,field_y=y)
    return indexed,configs


def summarize(write,index,cfgs,lock):
    combos={}
    # Combine matched model pairs by seed and origin; a trajectory is resampled once.
    for (eid,role,task,horizon,segment,metric),by in index.items():
        cfg=cfgs[eid]
        a=cfg["arm"]
        if not a["weight"]:
            continue
        candidate=(role,task,horizon,segment,metric,cfg["stage"],a["method"],a["variant"],a["features"],a["weight"],
                   a["intra"],a["inter"],a["random"],cfg.get("held_out"))
        matches=[k for k,c in cfgs.items() if c["seed"]==cfg["seed"] and c["stage"]==cfg["stage"]
                 and c.get("held_out")==cfg.get("held_out") and not c["arm"]["weight"]
                 and c["arm"].get("features")==a["features"] and
                 (cfg["stage"]!="reproduction" or c["arm"]["variant"]==a["variant"])]
        if len(matches)!=1:
            continue
        ref=index.get((matches[0],role,task,horizon,segment,metric),{})
        if not ref or set(ref)!=set(by):
            continue
        combo=combos.setdefault(candidate,(defaultdict(list),defaultdict(list),set(),a))
        combo[2].add(cfg["seed"])
        for f in ref.keys() & by.keys():
            combo[0][f].append(np.mean(ref[f]))
            combo[1][f].append(np.mean(by[f]))
    summary=[]
    for k,(a,b,seeds,arm) in combos.items():
        if len(seeds)!=3 or not a:
            continue
        role,task,horizon,segment,metric,stage,method,var,feat,weight,intra,inter,random,fold=k
        direct_metric=metric in ("fluctuation_ratio","effective_rank")
        effect,lo,hi,n=confidence(a,b) if not direct_metric else (0,0,0,len(a))
        index_id=f"bootstrap-{stage}-{method}-{var}-{feat}-{weight:g}-{int(intra)}{int(inter)}{int(random)}-{fold}"
        desc=dict(experiment_id=index_id,split=role,task=task,prediction_horizon=horizon,segment=segment,stage=stage,method=method,
                  contrastive_type=var,input_features=feat,cl_enabled=1,cl_weight=weight,
                  intra_cl_enabled=int(intra),inter_cl_enabled=int(inter),random_cl_enabled=int(random),
                  fold=fold,reference_method="matched No-CL")
        if direct_metric:
            plain=float(np.mean([np.mean(v) for v in a.values()]))
            adjusted=float(np.mean([np.mean(v) for v in b.values()]))
            write_value(write,desc,metric+"_matched_nocl",plain)
            write_value(write,desc,metric+"_cl",adjusted)
        else:
            for label,res in zip(("gain","ci95_low","ci95_high","trajectories"),(effect,lo,hi,n)):
                write_value(write,desc,metric+"_"+label,res)
        if (stage=="closed" and task=="B" and
                (role in ("test","cylinder","fit")) and
                segment in (f"1-{horizon}","121-180","181-360","301-360")):
            line=dict(role=role,method=method,metric=metric,horizon=horizon,segment=segment,n=n,fold=fold,
                      primary=not random and arm==lock["selected"].get(method),arm=arm)
            if direct_metric:
                line.update(no_cl=plain,cl=adjusted)
            else:
                line.update(gain=effect,low=lo,high=hi)
            summary.append(line)
    return summary


def write_shards(index_path,lock,limit):
    """Write complete independently readable pieces of one ordered logical CSV."""
    scratch=CACHE/"export-parts"
    scratch.mkdir(parents=True,exist_ok=True)
    suffix="-index.json"
    if not index_path.name.endswith(suffix):
        raise ValueError(f"Index filename must end in {suffix}")
    prefix=index_path.name[:-len(suffix)]
    futures=[]
    raw=None
    count=0
    num=0
    catalog_fields=("stage","split","task","prediction_horizon","experiment_id")
    catalog={k:set() for k in catalog_fields}
    def compress(src,i,rows,values):
        dest=index_path.parent/f"{prefix}.part-{i:03}.csv.xz"
        partial=dest.with_suffix(".partial")
        with partial.open("wb") as f:
            subprocess.run(["xz","-T2","-4","-c",str(src)],stdout=f,check=True)
        h=hashlib.sha256()
        with partial.open("rb") as f:
            for b in iter(lambda:f.read(2**20),b""):
                h.update(b)
        partial.replace(dest)
        src.unlink()
        result=dict(file=dest.name,rows=rows,bytes=dest.stat().st_size,sha256=h.hexdigest(),
                    contains={k:sorted(v) for k,v in values.items() if v})
        assert result["bytes"]<60_000_000,result
        print(result["file"],rows,result["bytes"],result["sha256"],flush=True)
        return result
    seq=0
    with ThreadPoolExecutor(4) as pool:
        def flush():
            nonlocal raw,count,catalog
            if raw is not None:
                raw.close()
                futures.append(pool.submit(compress,path,seq,count,catalog))
                catalog={k:set() for k in catalog_fields}
                raw=None
                count=0
        def write(row):
            nonlocal raw,writer,path,seq,count,num
            if raw is None:
                seq+=1
                path=scratch/f"part-{seq:03}.csv"
                raw=path.open("w",encoding="utf8",newline="",buffering=2**20)
                writer=csv.writer(raw)
                writer.writerow(COLUMNS)
            for k, distinct in catalog.items():
                value=row.get(k)
                if value not in (None, ""):
                    distinct.add(str(value))
            writer.writerow(map(row.get,COLUMNS))
            count+=1
            num+=1
            if count==limit:
                flush()
        writer=path=None
        indexed,configs=make_rows(write)
        summary=summarize(write,indexed,configs,lock)
        flush()
        parts=[x.result() for x in futures]
    assert {x["method"] for x in summary if x["primary"]}==set(DIRECTIONS)
    assert sum(x["rows"] for x in parts)==num
    data=dict(format="ordered independently readable XZ-compressed CSV shards",rows=num,
              parts=parts,columns=COLUMNS,reader="pandas.read_csv(path, compression='xz', chunksize=250000)")
    tmp=index_path.with_suffix(".partial")
    tmp.write_text(json.dumps(data,indent=2)+"\n")
    tmp.replace(index_path)
    (CACHE/"summary.json").write_text(json.dumps(dict(rows=num,summary=summary),indent=2)+"\n")
    print(num,len(parts),index_path,flush=True)



def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--output",type=Path,default=OUT/"contrastive-long.csv.gz")
    arg.add_argument("--index",type=Path)
    arg.add_argument("--rows-per-part",type=int,default=2_000_000)
    opts=arg.parse_args()
    if opts.index:
        write_shards(opts.index,json.loads(LOCK.read_text()),opts.rows_per_part)
        return
    temp=opts.output.with_suffix(".partial")
    lock=json.loads(LOCK.read_text())
    num=0
    with contextlib.ExitStack() as stack:
        raw=stack.enter_context(temp.open("wb"))
        if opts.output.name.endswith(".xz"):
            compressed=stack.enter_context(lzma.LZMAFile(raw,"w",preset=6))
        else:
            compressed=stack.enter_context(gzip.GzipFile(fileobj=raw,mode="wb",mtime=0,filename=""))
        with io.TextIOWrapper(compressed,encoding="utf8",newline="") as f:
            writer=csv.DictWriter(f,COLUMNS)
            writer.writeheader()
            def write(row):
                nonlocal num
                writer.writerow(row)
                num+=1
            index,configs=make_rows(write)
            summary=summarize(write,index,configs,lock)
    assert {x["method"] for x in summary if x["primary"]}==set(DIRECTIONS)
    temp.replace(opts.output)
    (CACHE/"summary.json").write_text(json.dumps(dict(rows=num,summary=summary),indent=2)+"\n")
    print(num,opts.output,opts.output.stat().st_size,flush=True)


if __name__=="__main__":
    main()
