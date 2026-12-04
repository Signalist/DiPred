"""Source-validation diagnostics. A projected target is used exclusively for scoring."""
import sys
import pandas as pd
import torch
from .source import OUT, CONFIG, configure, inputs, columns, package, rows, write_json

def get_model(back):
    return torch.load(OUT/f"source-{back}.pt",map_location="cuda")

def select(back):
    m=get_model(back)
    results=[]
    re_by_file={r["file"]:r["re"] for r in rows("val")}
    for file,h,b,p,y in package(back,"val"):
        e=y-p
        x=inputs(h[1:],b[1:],p[1:],e[:-1],m["spatial"]).double()/m["scale"]
        target=columns(e[1:]).double()
        for name,vec in m["dirs"].items():
            a=target@vec
            for features,w in [("current",m["now"]),("history",m["w"])]:
                pred=x[:,:,:len(w)]@(w@vec)
                correction=pred@vec.T
                results.append(dict(file=file,re=re_by_file[file],direction=name,features=features,
                    base=float(target.square().mean()),oracle=float(a.square().sum(-1).mean()/40),
                    corrected=float((target-correction).square().mean()),windows=len(x)))
    d=pd.DataFrame(results)
    d.to_csv(OUT/f"probe-{back}.csv",index=False)
    scores=d.groupby(["direction","features"])[["base","oracle","corrected"]].mean()
    rank1=scores.xs("history",level="features").drop("predictable2")
    best=rank1.corrected.idxmin()
    promote=bool(rank1.loc[best,"corrected"]<rank1.loc[best,"base"])
    print(scores.to_string(),best,promote,flush=True)
    write_json(OUT/f"probe-lock-{back}.json",dict(direction=best,promote=promote))

if __name__=="__main__":
    configure()
    with torch.inference_mode():select(sys.argv[1])
