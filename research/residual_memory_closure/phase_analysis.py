"""Compare single lawful refreshes with the original state and the strong reference, by file."""
import numpy as np
import pandas as pd
from research.residual_autoresearch.analysis import reference,paired
from .common import OUT,SEEDS


def values(path):
    with np.load(path) as z:
        f=z["frame"][:,0].astype(float);files=z["files"]
        return np.stack([f[files==k].mean((0,1)) for k in np.unique(files)]),np.unique(files)


def main():
    target=OUT/"phase";data={}
    for k in ["legal","phase","amplitude","spectral-plain"]:
        runs=[]
        for s,b in SEEDS.items():
            path=reference("calibration","short",k,b) if k=="spectral-plain" else target/f"calibration-{k}-{s}.npz"
            v,ids=values(path);runs.append(v)
            if k!="legal":assert np.array_equal(ids,files)
            else:files=ids
        data[k]=np.stack(runs)
    rows=[]
    for k in ("phase","amplitude"):
        for ref in (("legal","spectral-plain","amplitude") if k=="phase" else ("legal","spectral-plain")):
            for span,sl in [("all",slice(None)),("tail",slice(5,None))]+[(str(i),slice(i-1,i)) for i in range(1,21)]:
                for j,key in [(0,"mse"),(1,"dynamic")]:
                    a=data[k][:,:,sl,j].mean(2);b=data[ref][:,:,sl,j].mean(2)
                    for name,x,y in [("paired",a.mean(0),b.mean(0))]+[(str(s),x,y) for s,x,y in zip(SEEDS,a,b)]:
                        rows.append((k,ref,span,key,name,len(files),x.mean(),y.mean(),*paired(x,y)))
    pd.DataFrame(rows,columns="method reference leads metric seed files candidate_value reference_value gain lo hi wins".split()).to_csv(target/"paired.csv",index=False)
if __name__=="__main__":main()
