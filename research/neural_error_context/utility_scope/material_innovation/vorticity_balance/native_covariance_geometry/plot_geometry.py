"""Plot native covariance diagnostics against complete true 20-lead baselines."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from issue_draws import ROOT,cache
from run_innovations import read_json
from spectral_phase_data import load as panels
import torch

OUT=ROOT/"figures"
COMMON=dict(aligned="Aligned joint covariance",frame_scrambled="Frame-marginal control",
            space_shift="Displaced local covariance",frozen_base="Frozen strong point",native="Native DiPred")


def main():
    OUT.mkdir(exist_ok=True)
    p=ROOT/"diagnosis"/"physical_leads.csv.gz"
    proof=ROOT/"diagnosis"/"receipt.json"
    meta=read_json(ROOT/"issue.json")
    assert read_json(proof)["products"][p.name]==sha_file(p)
    raw=pd.read_csv(p)
    source,_=panels()
    curves=[]
    for domain,a in source.items():
        blob=cache(domain)
        assert sha_file(blob)==meta["sources"][domain]["fingerprint"]
        x=torch.load(blob,map_location="cpu",weights_only=False)
        ids=x["indices"]
        native=(a.target[ids]-a.native[ids]).double().square().mean((1,3,4)).cpu().tolist()
        rows=[dict(file=r["file"],rate=r["rate"],arm="native",lead=k,mse=v)
              for r,z in zip(x["rows"],native) for k,v in enumerate(z,1)]
        b=pd.DataFrame(rows)
        for test,group in raw[raw.modality.eq(domain)].groupby("test"):
            labels=dict(COMMON,history="Pure-history rank-two span") if test=="projection" else COMMON
            for rate in (1,2):
                q=pd.concat((b[b.rate.eq(rate)],group[group.rate.eq(rate)]))
                z=q.groupby(["file","arm","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
                assert z.index.tolist()==list(range(1,21)) and set(z)==set(labels)
                render(z,labels,OUT/f"{test}_{domain}_rate{rate}")
                curves.append(z.assign(test=test,domain=domain,rate=rate).reset_index())
    pd.concat(curves,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    imgs=list(OUT.glob("*.png"))
    assert len(imgs)==16 and all(Image.open(x).size==(1500,600) for x in imgs)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),diagnosis=sha_file(proof),
          products={x.name:sha_file(x) for x in OUT.iterdir() if x.name!="receipt.json"}))


if __name__=="__main__":
    main()
