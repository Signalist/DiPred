"""Pre-register same-count source substitutions using legal source metadata only."""

from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

from build_relative_source import OUT as FOLDED
from fit_phase import GZIP, save, trusted
from fit_shear_transfer import OUT as SCHEDULE
from kinematics_data import digest

HERE=Path(__file__).resolve().parent
CHECK=HERE/"sim_source_preflight"
OUT=HERE/"coverage_schedule"


def selected(pool,n):
    ordered=sorted(pool.file.unique(),key=lambda f:sha256(f"staged-coverage-42:{f}".encode()).hexdigest())
    assert len(ordered)>=n
    return ordered[:n]


def rows_rank(group, keys):
    rank=group.groupby(keys).origin.rank(method="dense")-1
    span=group.groupby(keys).origin.transform("nunique")-1
    return group.assign(location_rank=np.divide(rank,span.clip(lower=1)))


def run():
    OUT.mkdir(exist_ok=True)
    trusted(CHECK,"registered.csv.gz")
    trusted(FOLDED,"folds.csv.gz")
    trusted(SCHEDULE/"42","draws.csv.gz")
    source=pd.read_csv(FOLDED/"folds.csv.gz")
    sim=pd.read_csv(CHECK/"registered.csv.gz").query("eligible and rate==1").reset_index(drop=True)
    source=rows_rank(source,["domain","file","rate"])
    sim=rows_rank(sim,["domain","file","rate"])
    reference=pd.read_csv(SCHEDULE/"42"/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    standard=source.query('domain=="rayleigh_benard" and panel=="canonical" and rate==1')
    old_files=selected(standard,8)
    picked=[]
    for tag in ("numerical_cylinder","numerical_fsi"):
        q=sim[sim.domain.eq(tag)]
        picks=selected(q,4)
        picked.append(q[q.file.isin(picks)])
    new=pd.concat(picked)
    higher=zip(*(list(z.file.drop_duplicates()) for z in picked))
    new_files=[f for pair in higher for f in pair]
    changed=[]
    for step,cases in enumerate(reference,1):
        old=source.iloc[cases]
        workable=np.flatnonzero(old.domain.eq("rayleigh_benard") & old.panel.eq("canonical") & old.rate.eq(1))
        if not len(workable):
            continue
        slot=workable[(step-1)%len(workable)]
        old_index=int(cases[slot])
        fields=source.loc[old_index]
        used=set(old.drop(old_index).file)
        index=len(changed)
        options=old_files[index%len(old_files):]+old_files[:index%len(old_files)]
        old_name=next(f for f in options if f not in used and f!=fields.file)
        new_name=new_files[index%len(new_files)]
        record=dict(step=step,slot=slot,original_index=old_index,
                    orig_input=fields.input_sha256,orig_file=fields.file,orig_rank=fields.location_rank)
        for kind,table,name in (("same_domain",standard,old_name),("new_domain",new,new_name)):
            avail=table[table.file.eq(name)]
            closest=(avail.location_rank-fields.location_rank).abs().idxmin()
            r=avail.loc[closest]
            record.update({f"{kind}_{k}": r[k] for k in ("domain","file","rate","origin","input_sha256","location_rank")})
            record[f"{kind}_index"]=int(closest)
        changed.append(record)
    table=pd.DataFrame(changed)
    assert table.step.is_unique and table.same_domain_rate.eq(1).all() and table.new_domain_rate.eq(1).all()
    assert table.same_domain_file.nunique()==8 and table.new_domain_file.nunique()==8
    table.to_csv(OUT/"substitutions.csv.gz",index=False,compression=GZIP)
    save(OUT,code=digest(Path(__file__)),protocol=digest(HERE/"COVERAGE_PROTOCOL.md"),seed=42,
         current_roster=digest(FOLDED/"receipt.json"),available_source=digest(CHECK/"receipt.json"),
         draw=digest(SCHEDULE/"42"/"draws.csv.gz"),fixed_updates=len(reference),substitutions=len(table),
         max_replaced_slots=1,same_domain_originals=old_files,new_domain_originals=new_files,
         updates=0,new_native_denoises=0,new_confirmation_opened=0)
    print(len(table),"substitutions,",table["new_domain_domain"].value_counts().to_dict(),flush=True)


if __name__=="__main__":
    run()
