"""Physical scoring summaries with common trajectories and genuinely paired training seeds."""
import argparse
import numpy as np
import pandas as pd
from research.observable_dynamics.score import BASE,FRAMES,WINDOWS
from research.residual_autoresearch.analysis import reference,byfile,paired
from research.residual_autoresearch.record import OUT as PREVIOUS
from .common import OUT,SEEDS
from .lock import REF,verify

METRICS=FRAMES+WINDOWS
PREVSEED={337:271,719:811,1301:1601}
PREV={"short":("F-FIR",1400),"unobserved":("J-G",520),"lttta":("V-NULL",1400)}
KEY=["role","task","method"]


def scores(roles):
    frames=[];costs=[]
    def add(path,role,task,method,seed):
        frame,c=byfile(path)
        frame=frame.assign(role=role,task=task,method=method,seed=seed)
        frames.append(frame)
        costs.append((role,task,method,seed,*c))
    for p in sorted((OUT/"legal").glob("*.npz")):
        role,task,name,mode=p.stem.split("_")
        if role not in roles:continue
        family,seed,width=name.rsplit("-",2)
        method=family+("-"+width if width!="w32" else "")+("/"+mode if mode!="normal" else "")
        add(p,role,task,method,int(seed))
    for role in roles:
        for task in BASE:
            previous,steps=PREV[task]
            for s,sm in SEEDS.items():
                for method in dict.fromkeys(("raw","simple",REF[task],BASE[task],"spectral-plain","age-learned")):
                    p=reference(role,task,method,sm)
                    if p.exists() and (method!="raw" or sm==42):add(p,role,task,method,s)
                p=PREVIOUS/"legal"/f"{role}_{task}_{previous}_{PREVSEED[s]}_{steps}.npz"
                if p.exists():add(p,role,task,"previous-"+previous,s)
    return pd.concat(frames,ignore_index=True),pd.DataFrame(costs,columns=KEY+["seed","seconds","batch_calls","cases","windows"])


def main(phase):
    if phase=="final":verify()
    roles=["calibration","validation"]+(["test","cylinder"] if phase=="final" else [])
    frame,cost=scores(roles)
    dest=OUT/("tables" if phase=="final" else "source-tables");dest.mkdir(exist_ok=True)
    def save(data,name):
        data.to_csv(dest/name,index=False,float_format="%.10g")
    save(cost,"calls.csv")
    by=frame.groupby(KEY+["seed","file","start","block"],as_index=False)[METRICS].mean()
    for value in ["mse","dynamic"]:
        idx=by.groupby(KEY+["seed","file"])[value].idxmax()
        save(by.loc[idx,KEY+["seed","file","start","block","mse","dynamic","pred_fluctuation","truth_fluctuation"]],"worst-"+value+".csv.gz")
    wc=frame.groupby(KEY+["seed","file","block","channel"],as_index=False)[METRICS].mean()
    save(wc,"file-window-seed.csv.gz")
    per=wc.groupby(KEY+["seed","file"],as_index=False)[METRICS].mean()
    per["group"]=per.file.str.split("_").str[0]
    per["simple_seed"]=per.seed.map(SEEDS)
    save(per,"file-seed.csv.gz")
    save(per.groupby(KEY+["seed","simple_seed"],as_index=False)[METRICS].mean(),"seeds.csv")
    files=per.groupby(KEY+["group","file"],as_index=False)[METRICS].mean()
    save(files.groupby(KEY,as_index=False)[METRICS].mean(),"aggregate.csv")
    regimes=files.groupby(KEY+["group"])
    reg=regimes[METRICS].mean();reg.insert(0,"files",regimes.size())
    save(reg.reset_index(),"regimes.csv")
    save(wc.groupby(KEY+["block","channel"],as_index=False)[METRICS].mean(),"channels-windows.csv")
    # A raw prediction does not depend on SimpleRes. Duplicate only for pairing and never count as additional files.
    raw=per[per.method=="raw"]
    pairdata=pd.concat([per]+[raw.assign(seed=s,simple_seed=SEEDS[s]) for s in SEEDS if s!=337])
    rows=[]
    for (role,task),g in pairdata.groupby(["role","task"]):
        methods=g.method.unique()
        for metric in ("mse","dynamic","dynamic_amplitude","dynamic_phase","pred_fluctuation"):
            tab=g.pivot(index=["file","seed"],columns="method",values=metric)
            for candidate in methods:
                if not candidate.startswith(("direct-","unobserved-","lttta-","previous-")):continue
                compare=set([REF[task],BASE[task],"raw","simple","age-learned","previous-"+PREV[task][0]])
                for k in ["direct-FULL","direct-POOL","direct-RFULL","direct-RPOOL","direct-RTIED","direct-RLOW","direct-RSHRINK",task+"-CARRY",task+"-RESET",task+"-CARRY260",task+"-RESET260"]:
                    if k in methods:compare.add(k)
                for ref in sorted(compare.intersection(methods)-{candidate}):
                    sub=tab[[candidate,ref]].dropna()
                    if not len(sub):continue
                    matched=sub.groupby(level="file").mean()
                    rows.append((role,task,metric,candidate,ref,len(matched),sub.index.get_level_values("seed").nunique(),*paired(matched[candidate],matched[ref])))
    save(pd.DataFrame(rows,columns=KEY[:2]+["metric","method","reference","files","seeds","gain","lo","hi","wins"]),"paired.csv")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("phase",choices=["source","final"]);main(ap.parse_args().phase)
