"""Summarize the preselected historical-message arm against every frozen transfer arm."""

from pathlib import Path

import pandas as pd

from kinematics_data import digest
from run_innovations import HERE, read_json, write
from score_innovations import METRICS, boot, gain

ROOT = HERE/"transfer"
CANDIDATE = "history"


def main():
    source=ROOT/"results"
    audit=read_json(source/"receipt.json")
    stats=[]
    for scope,rel in (("whole","files.csv"),("common_clock","common_clock.csv.gz")):
        assert audit["products"][rel]==digest(source/rel)
        d=pd.read_csv(source/rel)
        views = [("all",d),*((str(k),z) for k,z in d.groupby("rate"))]
        for cad,t in views:
            for seed in (0,*sorted(t.seed.unique())):
                q=t if seed==0 else t.loc[t.seed.eq(seed)]
                for m in METRICS if scope=="whole" else ("mse",):
                    wide=q.groupby(["group","file","arm"])[m].mean().unstack("arm")
                    for r in sorted(set(wide)-{CANDIDATE}):
                        pair=wide[[CANDIDATE,r]].dropna()
                        p=boot(pair,gain)
                        stats.append(dict(scope=scope,rate=cad,seed=seed,metric=m,candidate=CANDIDATE,reference=r,
                                          candidate_wins=int(pair[CANDIDATE].lt(pair[r]).sum()),**p))
    table=ROOT/"historical_message_pairs.csv"
    pd.DataFrame(stats).to_csv(table,index=False)
    write(ROOT/"historical_message_receipt.json",dict(code=digest(Path(__file__)),source=digest(source/"receipt.json"),
         candidate_check=digest(ROOT/"freeze.json"),pairs=digest(table),
         independent_confirmation_opened=0,new_native_denoises=0))
    print(len(stats),"paired comparisons of the preselected head",flush=True)


if __name__=="__main__":
    main()
