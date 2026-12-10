"""Register nested, source-only groups for cross-fitting the history anchor."""
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
from load_signal import ROOT
from matched_modality import ISSUE, LEDGER
from ridge_data import FOLDS
from run_innovations import read_json


def main():
    binding=read_json(ISSUE)
    assert binding["issued_csv"]==sha_file(LEDGER) and binding["target_values_read"]==0
    ids=pd.read_csv(LEDGER,usecols=["file","group","boundary","rate"])
    assert len(ids)==64 and len(ids.groupby("file"))==16 and len(ids.groupby("group"))==6
    nested=[]
    for i, held in enumerate(FOLDS):
        source=ids[~ids.group.isin(held)]
        for group in sorted(source.group.unique()):
            train=source[~source.group.eq(group)]
            cross=source[source.group.eq(group)]
            assert len(train)>=8 and len(cross)>0
            assert not train.file.isin(cross.file).any()
            assert not train.group.isin(held).any() and not cross.group.isin(held).any()
            nested.append(dict(outer_fold=i,outer_held_groups=list(held),inner_held_group=int(group),
                inner_training_files=sorted(train.file.unique().tolist()),
                inner_training_windows=len(train),out_of_fit_files=sorted(cross.file.unique().tolist()),
                out_of_fit_windows=len(cross)))
        blocks=[n for n in nested if n["outer_fold"]==i]
        assert len(blocks)==4 and sum(n["out_of_fit_windows"] for n in blocks)==len(source)
    result=dict(code=sha_file(Path(__file__)),source=sha_file(ISSUE),ledger=sha_file(LEDGER),scopes=nested,
                target_reads=0,stage="registered before inner anchor fitting",
                test_signals="all previously used, no independent reserve")
    out=ROOT/"inner_folds.json"
    if out.exists():
        assert read_json(out)==result
    else:
        write(out,result)
    print(f"Registered {len(nested)} disjoint inner-held groups across {len(FOLDS)} outer folds.")


if __name__=="__main__":
    main()
