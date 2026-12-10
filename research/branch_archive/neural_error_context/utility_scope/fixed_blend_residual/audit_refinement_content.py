"""Reject physical overlap before issuance and verify new supervised targets."""

import argparse
from collections import defaultdict

import pandas as pd

from audit_coverage import write
from audit_mixed_piv_data import candidate_tiles,frames
from fit_phase import save
from issue_anchor import data
from piv_bridge import SPLITS,load
from stage_refinement_fields import OUT,filestamp,trusted_bank


def originals(observed,target=None):
    if target is None:
        target=observed
    return frames(observed["rows"],observed["x"],target["y"] if "y" in target else observed["x"])


def prior_frames():
    bank,stamp=load()
    real,all_={},set()
    for item in bank.values():
        t=frames(item["rows"],item["x"],item["y"])
        real.update(t)
        for z in t.values():
            all_.update(z)
    markers={}
    for name in ("source","development","simulation"):
        roster,pack,ref=data(name)
        groups=frames(roster.to_dict("records"),pack["x"],pack["y"])
        markers[name]=ref
        for k,z in groups.items():
            all_.update(z)
            if k[0].startswith("real_"):
                real.setdefault(k,{}).update(z)
    return real,all_,dict(numeric_source_bookmarks=markers,measured_reference=stamp)


def overlap(new,real,all_):
    exact=[]; discovered=[]; count={}
    for name,vals in new.items():
        count[name[1]]=[len(vals),len(set(vals)&all_)]
        if count[name[1]][1]:
            exact.append(name[1])
        for col,data_ in new.items():
            if name>=col:
                continue
            common=len(set(vals)&set(data_))
            if common:
                discovered.extend((name[1],col[1]))
    spatial=candidate_tiles(new,real)
    within=[r for r in candidate_tiles(new,new) if r["source"]!=r["held"]]
    all_local=spatial+within
    note=dict(rows=len(new),known_complete_frames=len(all_),prior_real_originals=len(real),
              exact_rejections=sorted(set(exact+discovered)),
              local_rejections=sorted({q["source"].split("/")[-1] for q in spatial} |
                          {q[f].split("/")[-1] for q in within for f in ("source","held")}))
    return note,count,all_local


def run(stage):
    OUT.mkdir(exist_ok=True)
    original,_=trusted_bank("observed")
    if stage=="target":
        state,_=trusted_bank("issue")
        target,_=trusted_bank("target")
        o=dict(x=state["raw"]["x"],rows=state["rows"])
        assert o["rows"]==target["rows"]
    else:
        o=original
        target=None
    real,all_,links=prior_frames()
    same=originals(o,target)
    verdict,counts,spatial=overlap(same,real,all_)
    excluded=set(verdict["exact_rejections"]+verdict["local_rejections"])
    m=pd.DataFrame(o["rows"])
    ids=m.index[~m.file.isin(excluded)].tolist()
    passed=m.iloc[ids]
    if stage=="target":
        for f,held in enumerate(SPLITS):
            train=passed[~passed.group.isin(held)]
            assert len(train)>=24 and train.file.nunique()>=6,(f,train.file.unique())
    fields=[dict(file=f,complete_frames=v[0],older_exact_overlap=v[1],allowed=f not in excluded) for f,v in sorted(counts.items())]
    pd.DataFrame(fields).to_csv(OUT/f"{stage}_frame_audit.csv",index=False)
    columns=["source","held","distinct_source_frames","distinct_held_frames","distinct_normalized_tiles"]
    pd.DataFrame(spatial,columns=columns).to_csv(OUT/f"{stage}_tile_audit.csv",index=False)
    evidence=dict(**links,**verdict,admitted_rows=ids,admitted_originals=int(passed.file.nunique()),
                  observed_receipt=filestamp(OUT/"observed.json"),hash_file=filestamp(OUT/f"{stage}_frame_audit.csv"),
                  local_file=filestamp(OUT/f"{stage}_tile_audit.csv"),
                  allowed_scope="existing physical grid and stride-aligned tiles",
                  new_native_denoises=0,new_confirmation_opened=0)
    if stage=="target":
        evidence.update(target_receipt=filestamp(OUT/"target.json"))
    write(OUT/f"{stage}_disjoint.json",evidence)
    print(stage,"admitted",len(ids),"windows across",int(passed.file.nunique()),"originals",verdict,flush=True)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=("observed","target"))
    run(a.parse_args().phase)
