"""Audit raw CSV record keys, protocol coverage and matched budgets before publication."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import lzma
from pathlib import Path
import math

import torch

from .cl_campaign import DIRECTIONS, LOCK, PROBE, SCREEN, fixed_controls
from .cl_evaluate import BASELINES, CODES, EVAL
from .cl_model import Arm
from .cl_source import CACHE, SEEDS
from .cl_train import RESULTS, name, screen_arms
from .common import OUT, ROOT


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()


def audits():
    import json
    selection=json.loads(LOCK.read_text())
    assert set(selection["selected"])==set(DIRECTIONS)
    assert sha(PROBE)==selection["calibration_sha256"]
    for path,digest in selection["input_hashes"].items():
        assert sha(ROOT/path)==digest,path
    source=torch.load(PROBE,map_location="cpu")
    expected={name(arm,seed,SCREEN,"fit") for arm in screen_arms() for seed in SEEDS}
    assert set(source)==expected
    assert all((RESULTS/(eid+".pt")).is_file() and (RESULTS/(eid+".csv")).is_file()
               and source[eid]["by_origin"] for eid in expected)
    for direction in DIRECTIONS:
        arm=selection["selected"][direction]
        for seed in SEEDS:
            runs=[torch.load(p,map_location="cpu")["config"] for p in RESULTS.glob(f"closed-fit-*-{seed}.pt")]
            match=next(c for c in runs if c["arm"]==arm)
            base=next(c for c in runs if c["arm"]["method"]=="no-cl" and c["arm"]["features"]==arm["features"])
            random=dict(arm,random=True)
            rand=next(c for c in runs if c["arm"]==random)
            keys=("seed","parameter_count","training_parameter_count","span","steps","backbone_calls")
            assert all(match[k]==base[k]==rand[k] for k in keys),(direction,seed)
    for seed in SEEDS:
        configs=[torch.load(p,map_location="cpu")["config"] for p in RESULTS.glob(f"closed-fit-*-{seed}.pt")]
        controls=[c for c in configs if c["arm"]["features"]=="XP" and
                  (c["arm"]["method"]=="no-cl" or (c["arm"]["method"]=="cross-window" and
                  c["arm"]["variant"]=="default" and not c["arm"]["random"]))]
        assert {(c["arm"]["intra"],c["arm"]["inter"]) for c in controls}=={(False,False),(False,True),(True,False),(True,True)}
        assert len({(c["steps"],c["backbone_calls"],c["parameter_count"]) for c in controls})==1


    candidates={Arm(**c) for c in selection["selected"].values()}
    all_arms=candidates | {Arm("no-cl",a.features,0) for a in candidates} | set(fixed_controls())
    all_arms|={Arm(**{**c,"random":True}) for c in selection["selected"].values()}
    expected=0
    for seed in SEEDS:
        for arm in all_arms:
            eid=name(arm,seed,"closed","fit")
            cfg=torch.load(RESULTS/(eid+".pt"),map_location="cpu")["config"]
            assert cfg["span"]==9
            for role in ("calibration","test","cylinder"):
                for task in ("A","B","C"):
                    assert (EVAL/f"{eid}-{role}-{task}-legal.pt").is_file(),(eid,role,task)
                short,long=(torch.load(EVAL/(f"{eid}-{role}-B-legal"+suffix+".pt"),map_location="cpu")
                            for suffix in ("","-h360"))
                assert short.get("leads",180)==180 and long["leads"]==360 and short["checkpoint"]==long["checkpoint"]
                assert short["backbone_calls"]*2==long["backbone_calls"]
                assert len(short["results"])==len(long["results"])
                for a,b in zip(short["results"],long["results"]):
                    assert a["meta"]==b["meta"] and len(a["frame"])==9 and len(b["frame"])==18
                    assert all(torch.equal(a["frame"][j]["physical_mse"],b["frame"][j]["physical_mse"]) for j in range(9))
                    if a.get("forecast_prefix_sha256") and b.get("forecast_prefix_sha256"):
                        assert a["forecast_prefix_sha256"]==b["forecast_prefix_sha256"]
                if arm.method in ("no-cl","cross-window") and arm.features=="XP" and not arm.random:
                    state_reset=EVAL/f"{eid}-{role}-B-state-reset-h360.pt"
                    assert state_reset.is_file(),state_reset
                expected+=1
    for seed in SEEDS:
        for baseline in BASELINES:
            for role in ("calibration","test","cylinder"):
                for task in ("A","B","C"):
                    assert (EVAL/f"{baseline}-{seed}-{role}-{task}-legal.pt").is_file()
                if baseline!="Strong":
                    assert (EVAL/f"{baseline}-{seed}-{role}-B-legal-h360.pt").is_file()
        for features in ("X","XP","XPF","XPFcontrol"):
            for arm in (Arm("no-cl",features,0),Arm("diffusion",features)):
                eid=name(arm,seed,"closed","fit")
                cfg=torch.load(RESULTS/(eid+".pt"),map_location="cpu")["config"]
                if features=="XPF":
                    assert cfg["stage_grouped"]
                for role in ("calibration","test","cylinder"):
                    for task in ("A","B","C"):
                        assert (EVAL/f"{eid}-{role}-{task}-legal.pt").is_file()
        winner=Arm(**selection["selected"]["regime"])
        for group in (8850,10125):
            for arm in (Arm("no-cl","XP",0),winner,Arm(**{**selection["selected"]["regime"],"random":True})):
                eid=name(arm,seed,"closed",str(group))
                cfg=torch.load(RESULTS/(eid+".pt"),map_location="cpu")["config"]
                assert cfg["held_out"]==group
                score=torch.load(EVAL/f"{eid}-fit-B-legal.pt",map_location="cpu")
                assert all(int(m["file"].split("_",1)[0])==group for b in score["results"] for m in b["meta"])
        diagnoses=[a for a in candidates if a.method in ("conditional","cross-window") or
                   any(r["arm"]==vars(a) and min(r["per_seed"])>0
                       for r in selection["calibration_ranking"][a.method])]
        for arm in set(diagnoses+[Arm("no-cl",a.features,0) for a in diagnoses]):
            eid=name(arm,seed,"closed","fit")
            for mode in CODES[1:]:
                assert (EVAL/f"{eid}-calibration-B-{mode}.pt").is_file()
    for ck in RESULTS.glob("reproduction-*.pt"):
        for role in ("calibration","test"):
            for task in ("A","B"):
                assert (EVAL/f"{ck.stem}-{role}-{task}-legal.pt").is_file()
            assert (EVAL/f"{ck.stem}-{role}-A-registered-short.pt").is_file()
    combo=json.loads((CACHE/"combination.json").read_text())
    if combo["selected"] is not None:
        for seed in SEEDS:
            a=Arm(**combo["selected"])
            eid=name(a,seed,"closed","fit")
            assert (RESULTS/(eid+".pt")).is_file()
            for role in ("calibration","test","cylinder"):
                for task in ("A","B","C"):
                    assert (EVAL/f"{eid}-{role}-{task}-legal.pt").is_file()
    return expected


def validate_csv(path):
    keys = ("experiment_id","split","task","geometry","trajectory_id","start_frame",
            "window_id","lead","channel","metric","diagnostic","segment","matrix_row",
            "matrix_col","training_step","field_x","field_y","field_type","prediction_horizon")
    points=defaultdict(lambda:defaultdict(int))
    matrix=defaultdict(int)
    bins=set()
    n=0
    op=lzma.open if path.name.endswith(".xz") else gzip.open
    with op(path,"rt",encoding="utf8",newline="") as f:
        for r in csv.DictReader(f):
            assert math.isfinite(float(r["value"]))
            key=tuple(r[k] for k in keys)
            # Retain compact 96-bit fingerprints for exact duplicate detection on this archive.
            h=hashlib.blake2b("\0".join(key).encode(),digest_size=12).digest()
            if h in bins:
                raise ValueError(("duplicate key",key))
            bins.add(h)
            n+=1
            if r["metric"]=="physical_mse" and r["lead"] and r["window_id"]:
                run=tuple(r[k] for k in ("experiment_id","split","task","geometry","trajectory_id","start_frame","diagnostic","channel","prediction_horizon"))
                i=int(r["lead"])
                assert int(r["window_id"])==(i-1)//20+1
                points[run][i]+=1
            if r["metric"] in ("latent_gram","target_gram"):
                m=tuple(r[k] for k in ("experiment_id","split","task","geometry","trajectory_id","start_frame",
                                       "diagnostic","metric","window_id","prediction_horizon"))
                matrix[m]+=1
    for run,counts in points.items():
        assert sorted(counts)==list(range(1,int(run[-1])+1)) and set(counts.values())=={1},run
    assert matrix and set(matrix.values())=={400}
    assert set(run[2] for run in points)=={"A","B","C"} and set(int(run[-1]) for run in points)=={20,180,360}
    return dict(rows=n,full_channel_trajectories=len(points),gram_matrices=len(matrix),sha256=sha(path),bytes=path.stat().st_size)


def validate_index(path):
    import json
    import numpy as np
    import pandas as pd
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.csv as pacsv
    from .cl_results import COLUMNS

    manifest=json.loads(path.read_text())
    keys=("experiment_id","split","task","geometry","trajectory_id","start_frame","window_id",
          "lead","channel","metric","diagnostic","segment","matrix_row","matrix_col","training_step",
          "field_x","field_y","field_type","prediction_horizon")
    groups=("experiment_id","split","task","geometry","trajectory_id","start_frame",
            "diagnostic","channel","prediction_horizon")
    metrics=defaultdict(int)
    matrices=defaultdict(int)
    forecasts=defaultdict(lambda:[0,361,0])
    hash_file=CACHE/"archive-record-keys.bin"
    n=0
    with hash_file.open("wb") as out:
        for part in manifest["parts"]:
            file=path.parent/part["file"]
            assert file.stat().st_size==part["bytes"] and sha(file)==part["sha256"]
            rows=0
            catalog={key:set() for key in part.get("contains",{})}
            with lzma.open(file,"rb") as f:
                header=next(csv.reader([f.readline().decode("utf-8")]))
                assert header==COLUMNS==manifest["columns"]
                dtype={k:pa.string() for k in set(keys)|set(catalog)}
                dtype["value"]=pa.float64()
                batches=pacsv.open_csv(f,read_options=pacsv.ReadOptions(column_names=header,block_size=8*2**20),
                    convert_options=pacsv.ConvertOptions(include_columns=list(dtype),column_types=dtype))
                for batch in batches:
                    assert batch["value"].null_count==0 and pc.all(pc.is_finite(batch["value"])).as_py()
                    table=batch.to_pandas()
                    for k, values in catalog.items():
                        values.update(v for v in table[k].unique() if v)
                    hashes=pd.util.hash_pandas_object(table[list(keys)],index=False).to_numpy(dtype="uint64")
                    hashes.tofile(out)
                    for k,num in table["metric"].value_counts().items():
                        metrics[k]+=num
                    sel=table[(table["metric"]=="physical_mse")&(table["lead"]!="")&(table["window_id"]!="")]
                    if not sel.empty:
                        sel=sel.assign(lead=sel["lead"].astype(int),window_id=sel["window_id"].astype(int))
                        assert (sel["window_id"]==(sel["lead"]-1)//20+1).all()
                        for k,r in sel.groupby(list(groups),dropna=False)["lead"].agg(["size","min","max"]).iterrows():
                            v=forecasts[k]
                            v[0]+=int(r["size"]);v[1]=min(v[1],int(r["min"]));v[2]=max(v[2],int(r["max"]))
                    grams=table[table["metric"].isin(["latent_gram","target_gram"])]
                    if not grams.empty:
                        for axis in ("matrix_row","matrix_col"):
                            assert grams[axis].astype(int).between(1,20).all()
                        matrix_groups=list(groups[:-2])+["prediction_horizon","window_id","metric"]
                        for k,c in grams.groupby(matrix_groups,dropna=False).size().items():
                            matrices[k]+=c
                    rows+=len(batch)
            assert rows==part["rows"]
            assert {k:sorted(v) for k,v in catalog.items()}==part.get("contains",{})
            n+=rows
            print("Verified",part["file"],rows,flush=True)
    assert n==manifest["rows"] and hash_file.stat().st_size==8*n
    hashes=np.memmap(hash_file,dtype="uint64",mode="r+")
    hashes.sort()
    for lo in range(0,n-1,1_000_000):
        hi=min(n-1,lo+1_000_000)
        assert np.all(hashes[lo:hi]!=hashes[lo+1:hi+1]),"Duplicate record key or hash collision"
    del hashes
    hash_file.unlink()
    assert all(v==[int(k[-1]),1,int(k[-1])] for k,v in forecasts.items())
    assert matrices and set(matrices.values())=={400}
    assert {k[2] for k in forecasts}=={"A","B","C"} and {int(k[-1]) for k in forecasts}=={20,180,360}
    assert {"physical_mse","dynamic_mse","mean_mse","source_ridge_probe_mse","gradient_cosine",
            "max_abs_gram_delta_vs_scale_0.02"}<=metrics.keys()
    return dict(rows=n,parts=len(manifest["parts"]),full_channel_trajectories=len(forecasts),
                gram_matrices=len(matrices),bytes=sum(p["bytes"] for p in manifest["parts"]))



def main():
    import json
    parser=argparse.ArgumentParser()
    parser.add_argument("path",type=Path,nargs="?",default=OUT/"contrastive-long.csv.gz")
    a=parser.parse_args()
    prefixes=audits()
    report=validate_index(a.path) if a.path.name.endswith("-index.json") else validate_csv(a.path)
    report["matched_180_360_panels"]=prefixes
    print(json.dumps(report),flush=True)
    (CACHE/"final-audit.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    main()
