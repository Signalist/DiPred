"""Render both absolute and Native-relative curves from all twenty observed errors."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from prepare_coverage import ROOT
from score_isolated_first import FIT,STRONG,build

OUT=ROOT/"isolated_figures"
LABELS={"native":"Native DiPred","simple_refit":"SimpleRes","ordinary_logit":"Frozen logit",
        "k4":"Logit + recurrent","parallel":"Logit + parallel","logit_isolated":"Logit + isolated first lead",
        "prior_final":"Prior final","prior_regular":"Prior final + parallel","prior_isolated":"Prior final + isolated first lead"}


def main():
    OUT.mkdir(exist_ok=True)
    predicted,references,_=build()
    q=pd.concat([predicted[predicted.seed.eq(42)],references],ignore_index=True)
    q=q[q.checkpoint.eq(640)&q.label.isin(LABELS)]
    data=[]
    for (d,r),s in q.groupby(["domain","rate"]):
        a=s.groupby(["file","label","lead"]).mse.mean().groupby(level=[1,2]).mean().unstack(0)
        assert a.index.tolist()==list(range(1,21)) and set(a)==set(LABELS)
        render(a,LABELS,OUT/f"{d}_rate{r}")
        data.append(a.assign(domain=d,rate=r).reset_index())
    pd.concat(data,ignore_index=True).to_csv(OUT/"curves.csv",index=False)
    images=list(OUT.glob("*.png"))
    assert len(images)==18 and all(Image.open(p).size==(1500,600) for p in images)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),data=sha_file(FIT/"receipt.json"),base=sha_file(STRONG/"receipt.json"),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
