"""Choose one update rate on disjoint source-validation trajectories, including zero."""
import sys
import pandas as pd
import torch
from .adapt import setup, Stream
from .source import CONFIG, OUT, configure, rows, package, write_json

def select(back):
    m=setup(back)
    families=["amp","site","direct_equal","direct_free","full3"] if back=="dipred" else ["amp","site"]
    policies={f"{f}_{step}":(f,step) for f in families for step in CONFIG["online_steps"]}
    records=[]
    for file,h,b,p,y in package(back,"val"):
        stream=Stream(m,policies)
        for j in range(len(h)):
            preds=stream.issue(h[j:j+1],b[j:j+1],p[j:j+1])
            obs=y[j:j+1]
            stats=stream.reveal(obs)
            if j:
                base=float((p[j]-obs).square().mean())
                for name,pred in preds.items():
                    f,step=policies[name]
                    records.append(dict(file=file,window=j+1,family=f,step=step,
                        mse=float((pred-obs).square().mean()),base=base,
                        fit_gain=stats[name][0],next_gain=stats[name][1]))
    d=pd.DataFrame(records)
    d.to_csv(OUT/f"validation-{back}.csv.gz",index=False)
    scores=d.groupby(["family","step"]).mse.mean().unstack()
    chosen=scores.idxmin(axis=1).to_dict()
    write_json(OUT/f"steps-{back}.json",chosen)
    print("warm base",d.base.mean(),"selection",chosen,"\n",scores.to_string(float_format=lambda x:f"{1e6*x:.4f}"),flush=True)

if __name__=="__main__":
    configure()
    with torch.inference_mode():select(sys.argv[1])
