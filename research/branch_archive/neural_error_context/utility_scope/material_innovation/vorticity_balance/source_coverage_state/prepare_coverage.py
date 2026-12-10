"""Verify archived source membership and prepare observation-only model inputs."""
import hashlib
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from run_innovations import read_json
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
CAD=ROOT.parents[2]/"cadence_train"
RAW=Path("/tmp/dipred-paired-cadence-train-v1")
CACHE=Path("/tmp/dipred-source-coverage-state-v1")
TRAIN=("fit","sim_fit")
HELD=("source_selection","sim_validation")
ROLES=(*HELD,*TRAIN)
REFERENCE=("native","simple_refit","strong_direct","prior_final","ordinary_ridge","ordinary_logit",
           "fixed_H","fforma6","empirical","persistence","past_mean")


def identity(blob):
    return blob["domain"],blob["file"]


def key(blob):
    return (blob["domain"],blob["file"],blob["origin"],blob["rate"],blob["member"])


def selection(role,source,lineage):
    meta=pd.DataFrame(source["meta"])
    excluded={a["file"] for a in lineage["files"] if not a["included"] and a["role"]==role}
    match=(meta.domain+"/"+meta.file).isin(excluded)
    selected=[]
    for _,b in meta[~match].groupby(["domain","file"],sort=True):
        if role=="sim_fit":
            order=sorted(b.boundary.unique())
            b=b[b.boundary.isin((order[0],order[-1]))]
        for _,c in b.groupby("rate"):
            if role=="fit" and len(c)>4:
                c=c.sort_values("origin").iloc[np.linspace(0,len(c)-1,4).round().astype(int)]
            selected.extend(c.index.to_list())
    return sorted(selected)


def fingerprints(rows,x,y):
    result=defaultdict(set)
    for i,row in enumerate(rows):
        observations=torch.cat((x[i],y[i]),dim=1).transpose(0,1).contiguous()
        for p in observations:
            tag=hashlib.sha256(p.numpy().tobytes()).digest()
            result[identity(row)].add(tag)
    return result


def paired_checks(rows,x,y):
    f={(m["domain"],m["file"],m["boundary"],m["rate"]):j for j,m in enumerate(rows) if "dt" in m}
    tests=0
    for (domain,file,boundary,rate),j in f.items():
        if rate==1:
            k=f[(domain,file,boundary,2)]
            assert abs(rows[j]["dt"]*2-rows[k]["dt"])<2e-5
            assert torch.equal(x[j,:,1::2],x[k,:,:,-10:] if x.ndim==6 else x[k,:,-10:])
            assert torch.equal(y[j,:,1::2],y[k,:,:10])
            tests+=1
    return tests


def load_raw(role):
    p=CAD/f"{role}_identity.json"
    config=read_json(p)
    file=RAW/config["cache"]
    assert sha_file(file)==config["sha"]
    blob=torch.load(file,map_location="cpu",weights_only=False)
    assert blob["identity"]==config["identity"] and len(blob["meta"])==config["windows"]
    return blob,config,sha_file(p)


def save(data,p):
    f=p.with_suffix(".tmp")
    torch.save(data,f)
    f.replace(p)


def source_bank():
    proof=read_json(ROOT/"coverage_source.json")
    result={}
    for role,v in proof["roles"].items():
        f=CACHE/f"{role}.pt"
        assert sha_file(f)==v["compact"]
        result[role]=torch.load(f,map_location="cpu",weights_only=False)
    return result


def main():
    configure()
    torch.set_num_threads(4)
    CACHE.mkdir(exist_ok=True)
    pair=CAD/"pair_lineage.json"
    lineage=read_json(pair)
    prior={}
    registry=[]
    findings=[]
    for role in ROLES:
        source,info,archive=load_raw(role)
        ii=selection(role,source,lineage)
        rows=[source["meta"][k] for k in ii]
        x,y=(source[k][ii] for k in ("x","y"))
        refs={name:source["refs"][ii,info["refs"].index(name)].contiguous() for name in REFERENCE}
        del source
        assert x.shape==y.shape==refs["native"].shape and tuple(x.shape[1:])==(2,20,32,64)
        assert all(x0.isfinite().all() for x0 in (*refs.values(),x,y))
        assert len(rows)==len({key(m) for m in rows})
        pair_count=paired_checks(rows,x,y)
        keep=[]
        content=fingerprints(rows,x,y)
        for identity_,sha in content.items():
            other={ref:len(s & sha) for ref,s in prior.items() if ref[0] in HELD and role in TRAIN and len(s & sha)>=5}
            key_overlap=any(ref[1:]==identity_ for ref in prior if ref[0] in HELD and role in TRAIN)
            valid=not other and not key_overlap
            keep.append((identity_,valid))
            findings.append(dict(role=role,domain=identity_[0],file=identity_[1],included=valid,
                                 same_file_in_held=key_overlap,max_shared_fields=max(other.values(),default=0)))
        keep={a for a,b in keep if b}
        good=[i for i,r in enumerate(rows) if identity(r) in keep]
        v=CACHE/f"{role}.pt"
        save(dict(rows=[rows[i] for i in good],x=x[good],y=y[good],refs={k:w[good] for k,w in refs.items()}),v)
        prior.update({(role,*a):b for a,b in content.items() if a in keep})
        registry.append((role,dict(parent_archive=archive,cache=info["sha"],compact=sha_file(v),
                                   selected_before_content_check=len(rows),windows=len(good),originals=len(keep),
                                   shared_clock_pairs_before_content_check=pair_count)))
        print(role,len(good),len(keep),"selected windows, originals",flush=True)
    f=ROOT/"content_files.csv"
    pd.DataFrame(findings).to_csv(f,index=False)
    write(ROOT/"coverage_source.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
          archived_lineage=sha_file(pair),roles=dict(registry),file_table=sha_file(f),
          new_native_denoises=0,unopened_confirmations_read=0))


if __name__=="__main__":
    main()
