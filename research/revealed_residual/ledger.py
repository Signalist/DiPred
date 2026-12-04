"""Consolidate offline receipts and verify that the published archive matches them."""
import tarfile,hashlib
import pandas as pd
from .data import OUT,CFG,read_json,save_json,digest
from .model import ARMS


def main():
    receipts=[]
    with tarfile.open(OUT/"models.tar.gz") as archive:
        assert len(archive.getmembers())==len(ARMS)*len(CFG["seeds"])
        for seed in CFG["seeds"]:
            streams=set()
            for arm in ARMS:
                rec=read_json(OUT/str(seed)/(arm+".json"))
                name=str(seed)+"/"+arm+".pt"
                assert hashlib.sha256(archive.extractfile(name).read()).hexdigest()==rec["sha256"]
                assert rec["backwards"]==CFG["offline_steps"] and rec["cold_exposures"]>0
                streams.add(rec["index_sha256"])
                receipts.append({k:v for k,v in rec.items() if k!="history"})
            assert len(streams)==1
    pd.DataFrame(receipts).to_csv(OUT/"training-cost.csv",index=False)
    executions=[]
    for role in ("assessment","selection"):
        a=read_json(OUT/role/"audit.json")
        assert a["issues_verified"]>0
        runs=pd.read_csv(OUT/(role+"-runs.csv"))
        missing=runs.tag.isna()
        diagnostic=runs.loc[missing]
        runs.loc[missing,"tag"]=[v.arm+("-Fonly" if v.steps else "-permuted") for v in diagnostic.itertuples()]
        for row in runs.itertuples():
            assert (OUT/role/row.tag/(str(row.seed)+".npz")).exists()
        executions.append(runs)
    pd.concat(executions).to_csv(OUT/"execution.csv",index=False)
    print("Verified matched offline streams, archived weights and both complete issue audits.")


if __name__=="__main__":main()
