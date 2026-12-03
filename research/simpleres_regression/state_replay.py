"""Score the historical selected 7,700-update Simple on its published trajectory splits."""
import json
import pandas as pd
import torch
from .data import OUT, ROOT, CACHE
from .evaluate import ref_delta
from .metrics import rows
from research.structured_residual.core import Native


@torch.no_grad()
def main():
    native=Native()
    result=[]
    for role in ("source_selection","development","historical"):
        h,b,y=torch.load(CACHE/f"corr-{role}.pt",map_location="cuda")
        meta=json.loads((OUT/f"corr-{role}-sources.json").read_text())["cases"]
        d=torch.cat([ref_delta("state_simple",x,p,native) for x,p in zip(h.split(12),b.split(12))])
        table=rows(meta,y-b,d,method="simple_fit",role=role)
        target={"source_selection":129.056,"development":151.059,"historical":114.425}[role]
        score=table.mse.astype(float).mean()*1e6
        print(role,score,"published",target,flush=True)
        assert abs(score-target)<.002
        result.append(table)
    pd.concat(result).to_csv(OUT/"state-simple.csv.gz",index=False)


if __name__=="__main__":
    main()
