"""Paired causal contrasts as a percentage of the same frozen backbone error."""
import pandas as pd
import numpy as np
from .data import OUT


def main():
    t=pd.read_csv(OUT/"factorial-files.csv")
    u=pd.read_csv(OUT/"architecture-files.csv").assign(design="distributed-2d",step=3600)
    t=pd.concat((t,u),ignore_index=True)
    result=[]
    pairs={
        "increase_coverage_900":{("sparse",900):1,("distributed",900):-1},
        "increase_coverage_3600":{("sparse",3600):1,("distributed",3600):-1},
        "longer_sparse":{("sparse",900):1,("sparse",3600):-1},
        "longer_distributed":{("distributed",900):1,("distributed",3600):-1},
        "coverage_by_duration":{("sparse",900):-1,("sparse",3600):1,("distributed",900):1,("distributed",3600):-1},
        "time_shared_vs_flat":{("distributed-2d",3600):1,("distributed",3600):-1}}
    for role in ("selection","confirmation"):
        g=t[t.role==role]
        for which in ("combined",7,42,109):
            x=g if which=="combined" else g[g.seed==which]
            wide=x.pivot_table(index="file",columns=["design","step"],values="mse")
            base=x.groupby("file").native.mean().loc[wide.index].to_numpy()
            i=np.random.default_rng(3194).integers(len(wide),size=(5000,len(wide)))
            for key,terms in pairs.items():
                a=sum(sign*wide[col].to_numpy() for col,sign in terms.items())
                ci=np.percentile(100*a[i].mean(1)/base[i].mean(1),[2.5,97.5])
                result.append(dict(role=role,seeds=which,contrast=key,
                      gain_points=100*a.mean()/base.mean(),lo=ci[0],hi=ci[1]))
    frame=pd.DataFrame(result)
    frame.to_csv(OUT/"factorial-contrasts.csv",index=False)
    print(frame.query("role=='confirmation' and seeds=='combined'").to_string(index=False))


if __name__=="__main__":
    main()
