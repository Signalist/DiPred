"""Register original-separated source folds for testing beyond the actual half blend."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

from fit_phase import save, trusted
from kinematics_data import digest

from fit_coverage import OUT as WIDE, PREFLIGHT

HERE=Path(__file__).resolve().parent
OUT=HERE/"state_source_registration"
FOLDS=4


def ordering(name):
    return sha256(f"clock-context-registered-v1:{name}".encode()).hexdigest()


def run():
    trusted(PREFLIGHT,"registered.csv.gz")
    trusted(WIDE,"selected_source.csv")
    seen=pd.read_csv(WIDE/"selected_source.csv")
    registered=pd.read_csv(PREFLIGHT/"registered.csv.gz",low_memory=False)
    index=["domain","file"]
    used=set(seen[index].itertuples(index=False,name=None))
    formerly=registered[index].apply(tuple,axis=1).isin(used)
    table=registered[registered.eligible & ~formerly].copy()
    assert not table[["matched_window","matched_distinct_nonuniform_frames"]].to_numpy().any()
    valid=table.groupby(index).rate.nunique().eq(2)
    assert valid.all()
    files=valid.index.to_frame(index=False).assign(order=lambda x:x.file.map(ordering))
    files=files.sort_values(["domain","order"])
    files["fold"]=files.groupby("domain").cumcount()%FOLDS
    joined=table.merge(files.drop(columns="order"),on=index,how="left",validate="many_to_one",sort=False)
    assert not joined.fold.isna().any()
    assert not used.intersection(joined[index].itertuples(index=False,name=None))
    assert joined.groupby(index).fold.nunique().eq(1).all()
    assert joined.groupby("domain").fold.nunique().eq(FOLDS).all()
    assert not joined.duplicated(["file","domain","origin","rate"]).any()
    out=joined.groupby(["domain","fold","rate"]).agg(windows=("file","size"),originals=("file","nunique")).reset_index()
    OUT.mkdir(exist_ok=True)
    joined.to_csv(OUT/"registered.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    out.to_csv(OUT/"summary.csv",index=False)
    save(OUT,code=digest(Path(__file__)),preflight=digest(PREFLIGHT/"receipt.json"),
         previous_source=digest(WIDE/"receipt.json"),protocol=digest(HERE/"NEXT_STATE.md"),
         folds=FOLDS,excluded_earlier_source_originals=len(used),originals=len(files),
         windows=len(joined),new_velocity_arrays_read=0,new_native_denoises=0,new_confirmation_opened=0)
    print(out.to_string(index=False))


if __name__=="__main__":
    run()
