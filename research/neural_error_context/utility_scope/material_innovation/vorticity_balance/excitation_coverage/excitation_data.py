"""Read frozen coverage archives and build equal-window within-Reynolds substitutions."""
import itertools
import re
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file
from issue_broader_settings import RECEIPT,REGISTER,TARGET,cache
from issue_released import REGISTER as ORIGINAL
from regime_data import HISTORY
from run_innovations import read_json

ROOT=Path(__file__).resolve().parent
POOLS=("narrow","broad")
LOAD_FIELDS=("x","y","c","h","b","truth","active","fixed")


def additional():
    proof=read_json(RECEIPT)
    label=read_json(TARGET)
    assert proof["registration"]==label["registration"]==sha_file(REGISTER)
    assert label["issue"]==sha_file(RECEIPT) and proof["target_values_read"]==0
    assert label["overlap"]["exact_overlap_against_evaluation"]==0
    files=(cache("issued"),cache("target"))
    assert sha_file(files[0])==proof["tensor"] and sha_file(files[1])==label["tensor"]
    a,b=(torch.load(f,map_location="cpu",weights_only=False) for f in files)
    assert "y" not in a and len(a["rows"])==len(b["rows"])==96
    k=("file","boundary","rate","group")
    assert all(tuple(p[v] for v in k)==tuple(q[v] for v in k) for p,q in zip(a["rows"],b["rows"]))
    assert all(row["native_denoises"]==4 for row in a["rows"])
    a["refs"][HISTORY]=a["refs"]["history_ensemble"]
    a["y"]=b["y"]
    return a,dict(coverage=sha_file(REGISTER),issued=sha_file(RECEIPT),labels=sha_file(TARGET))


def catalog():
    out={}
    for note,source in ((ORIGINAL,"narrow"),(REGISTER,"broader")):
        for row in read_json(note)["cases"]:
            name=row["file"]
            info=re.fullmatch(r"(\d+)_([\d.]+)\.h5",name)
            assert info and int(info[1])==int(row["group"]) and name not in out
            frequency=float(info[2])
            assert "frequency" not in row or float(row["frequency"])==frequency
            out[name]=(int(row["group"]),frequency,source)
    return out


def partition(meta,held_groups):
    narrow={g:sorted(f for f,(r,_,p) in meta.items() if r==g and p=="narrow")
            for g in sorted({r for r,_,p in meta.values() if p=="narrow"}) if g not in held_groups}
    broad={}
    preference={}
    for group,files in narrow.items():
        pool=sorted(f for f,(g,*_) in meta.items() if g==group)
        baseline={f:meta[f][1] for f in files}
        original_avg=sum(baseline.values())/len(files)
        if len(files)==1:
            broad[group]=files
            continue
        def score(subset):
            rate=[meta[f][1] for f in subset]
            return (round(max(rate)-min(rate),8),len(set(subset)&set(files)),
                    -round(abs(sum(rate)/len(rate)-original_avg),8))
        broad[group]=list(max(itertools.combinations(pool,len(files)),key=score))
        assert score(broad[group])>=score(files)
    left,right=[],[]
    for group,files in narrow.items():
        chosen=set(broad[group])
        old=set(files)
        dropped=sorted(old-chosen,key=lambda f:(meta[f][1],f))
        included=sorted(chosen-old,key=lambda f:(meta[f][1],f))
        assert len(dropped)==len(included)
        swap=dict(zip(dropped,included))
        for file in files:
            left.append(file)
            right.append(swap.get(file,file))
    assert len(left)==len(right) and len(set(right))==len(right)
    for j,(a,b) in enumerate(zip(left,right)):
        assert meta[a][0]==meta[b][0] and meta[a][0] not in held_groups
        preference[j]=(a,b)
    return preference


def indices(rows,slots,side):
    indices=[]
    for files in slots.values():
        q=rows[rows.file.eq(files[side])].sort_values(["boundary","rate"])
        assert q.boundary.tolist()==[120,120,300,300,500,500,700,700]
        assert q.rate.tolist()==[1,2]*4
        indices.extend(q.index.to_list())
    source=rows.loc[indices].reset_index(drop=True).copy()
    source["actual_file"]=source["file"]
    source["file"]=[f"slot_{i:02d}" for i in slots for _ in range(8)]
    return indices,source


def join(left,right,fields):
    combined={k:torch.cat((left[k],right[k])) for k in fields}
    combined["rows"]=pd.concat((left["rows"],right["rows"]),ignore_index=True)
    return combined
