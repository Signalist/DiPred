"""Score fixed physical lead records and render the complete forecast horizon."""
import pandas as pd
from PIL import Image

from acquire_poitiers import sha_file,write
from analyze_alignment import render
from score_orthogonal_confidence import comparisons


def save(output,rows,pairs,names,metadata):
    output.mkdir(parents=True,exist_ok=True)
    table=comparisons(rows,pairs)
    table.to_csv(output/"paired.csv",index=False)
    curves=[]
    keep=rows.arm.isin(names)&rows.checkpoint.isin((0,480))
    for (scope,rate),p in rows[keep].groupby(["scope","rate"]):
        mean=p.groupby(["file","arm","lead"]).mse.mean().groupby(level=["arm","lead"]).mean().unstack("arm")
        assert mean.index.tolist()==list(range(1,21))
        render(mean,{k:v for k,v in names.items() if k in mean},output/f"{scope}_{rate}")
        curves.append(mean.reset_index().assign(scope=scope,rate=rate))
    pd.concat(curves,ignore_index=True).to_csv(output/"curves.csv",index=False)
    images=list(output.glob("*.png"))
    assert len(images)==16 and all(Image.open(f).size==(1500,600) for f in images)
    write(output/"receipt.json",dict(render_code=sha_file(__file__),new_native_denoises=0,new_confirmation_opened=0,
                                     products={f.name:sha_file(f) for f in output.iterdir() if f.name!="receipt.json"},**metadata))
    return table
