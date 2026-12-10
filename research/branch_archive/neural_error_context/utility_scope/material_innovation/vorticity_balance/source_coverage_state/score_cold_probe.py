"""Pair readout errors by file without counting grid cells or overlapping times as replicates."""
import pandas as pd

from acquire_poitiers import sha_file,write
from probe_cold_readout import OUT
from score_coverage import compare
from run_innovations import read_json

PAIRS=(("learned_state","issued_pca"),("learned_state","time_shifted_state"),("learned_state","current"),
       ("learned_state","frozen_base"),("issued_pca","frozen_base"),("current","frozen_base"))


def main():
    target=OUT/"windows.csv"
    source=OUT/"receipt.json"
    assert read_json(source)["products"][target.name]==sha_file(target)
    q=pd.read_csv(target).rename(columns={"probe":"label"}).assign(clock=lambda x:x.rate)
    assert not q.duplicated(["fit","domain","file","origin","member","rate","label"]).any()
    records=[]
    for (fit,domain),v in q.groupby(["fit","domain"]):
        for a,b in PAIRS:
            records.extend(dict(fit=fit,arm=a,reference=b,**r) for r in compare(v,"mse",a,b) if r["domain"]!="macro")
    p=pd.DataFrame(records)
    dest=OUT/"paired.csv"
    p.to_csv(dest,index=False)
    write(OUT/"paired_receipt.json",dict(code=sha_file(__file__),readout=sha_file(source),table=sha_file(dest),repeats=2400))
    print(p.query("rate==0 & arm=='learned_state'")[["fit","domain","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
