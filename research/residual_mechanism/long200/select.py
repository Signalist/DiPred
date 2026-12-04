"""Rank only autonomous paths on source-selection trajectories, including all three seeds."""
import numpy as np
from .evaluate import RAW
from .data import LONG,C
from ..common import write_json


def main():
    candidates={20:["simple","native","direct","anchor","recent","anchor_only","trajectory_direct","trajectory_anchor","trajectory_recent"],
                1:["simple","native","direct","anchor","single_direct","single_anchor"]}
    ranked={}
    for s,names in candidates.items():
        rows=[]
        for k in names:
            scores=[]
            for seed in C["seeds"]:
                with np.load(RAW/f"selection-{s}-{k}-{seed}.npz") as raw:
                    f=raw["trajectory"]
                    vals=raw["mse"]
                    scores.append(np.mean([vals[f==name].mean(dtype="float64") for name in np.unique(f)]))
            rows.append(dict(method=k,mean=np.mean(scores) if np.isfinite(scores).all() else None,
                             seeds=[v if np.isfinite(v) else None for v in scores]))
        ranked[str(s)]=sorted(rows,key=lambda r:float("inf") if r["mean"] is None else r["mean"])
    write_json(LONG/"deployment.json",dict(criterion="minimum three-seed, five-file selection MSE among autonomous paths at each stride",
            ranking=ranked,chosen={k:v[0]["method"] for k,v in ranked.items()}))


if __name__=="__main__": main()
