"""Score the dewindowed counterpart of complete physical diagnostic MSE."""
import pandas as pd

from acquire_poitiers import sha_file,write
from issue_draws import ROOT
from run_innovations import read_json
from sampling_context.score_context import boot,gain

OUT=ROOT/"dynamic"


def main():
    OUT.mkdir(exist_ok=True)
    f=ROOT/"diagnosis"/"physical_leads.csv.gz"
    proof=f.parent/"receipt.json"
    assert read_json(proof)["products"][f.name]==sha_file(f)
    t=pd.read_csv(f).query("test=='projection'")
    records=[]
    for (domain,rep,rate),x in pd.concat((t,t.assign(rate=0))).groupby(["modality","repeat","rate"]):
        z=x.groupby(["group","file","arm"]).dynamic.mean().unstack()
        for r in ("frozen_base","history","space_shift","frame_scrambled"):
            records.append(dict(domain=domain,repeat=rep,rate=rate,reference=r,**boot(z[["aligned",r]],gain)))
    a=pd.DataFrame(records)
    table=OUT/"paired.csv"
    a.to_csv(table,index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),source=sha_file(proof),products={table.name:sha_file(table)}))
    print(a.query("rate==0")[["domain","repeat","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


if __name__=="__main__":
    main()
