"""Measure in-sample versus held history-anchor residuals on the same windows."""
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from load_signal import ROOT, measured_fold, source_provenance
from native_opportunity import moments, optimize
from ridge_data import FOLDS
from sampling_context.score_context import boot, gain
from scale_screen import binding

OUT=ROOT/"fit_shift"


def statistics(batch,role,fold):
    output=[]
    for scope in ("full","dynamic"):
        mse,terms=moments(batch,scope)
        dot,energy=terms["native_unique"]
        a=optimize(dot,energy,"patch4_positive")
        values=torch.stack((mse.mean(1),dot.sum(2).mean(1),energy.sum(2).mean(1),
                            (2*a*dot-a.square()*energy).sum(2).mean(1)),1).cpu().tolist()
        for row,v in zip(batch.rows,values):
            output.append(dict(file=row["file"],group=row["group"],rate=row["rate"],boundary=row["boundary"],
                               role=role,fold=fold,field=scope,mse=v[0],native_cross=v[1],
                               native_power=v[2],oracle_gain=v[3]))
    return output


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    blob,y,frozen=binding()
    raw=[]
    for fold in range(len(FOLDS)):
        for role in ("fit","held"):
            b=measured_fold(blob,y,frozen,fold,42,True,role)
            raw+=statistics(b,role,fold)
    table=pd.DataFrame(raw)
    key=["file","rate","boundary","field"]
    counts=table.groupby([*key,"role"]).size().unstack("role")
    assert len(counts)==128 and counts.held.eq(1).all() and counts.fit.eq(2).all()
    file_means=table.groupby([*key,"group","role"])[["mse","native_cross","native_power","oracle_gain"]].mean()
    file_means=file_means.groupby(level=["group","file","field","role"]).mean().reset_index()
    outcome=[]
    for scope, data in file_means.groupby("field"):
        m=data.pivot(index=["group","file"],columns="role",values="mse")
        baseline=boot(m[["fit","held"]],gain)
        for role,row in data.groupby("role"):
            outcome.append(dict(field=scope,role=role,**baseline,
               mse=row.mse.mean(),native_cross=row.native_cross.mean(),native_power=row.native_power.mean(),
               source_scale=row.native_cross.mean()/row.native_power.mean(),oracle_fraction=row.oracle_gain.mean()/row.mse.mean()))
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT/"windows.csv",index=False)
    result=pd.DataFrame(outcome)
    result.to_csv(OUT/"summary.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),source=source_provenance(),
          use="diagnostic only; training memberships overlap between history folds",new_denoises=0,
          products={p.name:sha_file(p) for p in OUT.glob("*.csv")}))
    print(result.to_string(index=False))


if __name__=="__main__":
    main()
