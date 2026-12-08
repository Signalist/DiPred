"""Aggregate matched parity replications without averaging their forecasts."""

from context_data import ROOT, SEEDS

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from fit_phase import GZIP, save, trusted
from kinematics_data import digest
from score_context import PARITY_REFERENCES, STAGES, physical

OUT = ROOT/"parity_replicates"


def run():
    OUT.mkdir(exist_ok=True)
    rows,receipts = [],{}
    for seed in SEEDS:
        initial = ROOT/"parity"
        d = initial if seed==42 and initial.exists() else ROOT/f"parity_{seed}"
        trusted(d,"physical_leads.csv.gz")
        part = pd.read_csv(d/"physical_leads.csv.gz",low_memory=False)
        assert part.seed.eq(seed).all()
        rows.append(part)
        receipts[seed] = digest(d/"receipt.json")
    raw = pd.concat(rows,ignore_index=True)
    key = ["domain","panel","role","file","member","origin","rate","arm","checkpoint","lead"]
    assert raw.groupby(key).seed.nunique().eq(len(SEEDS)).all()
    with TemporaryDirectory(prefix="dipred_parity_score_") as temp:
        score_input = Path(temp)
        path = score_input/"physical_leads.csv.gz"
        raw.to_csv(path,index=False,compression=GZIP)
        save(score_input,replicates=receipts,new_native_denoises=0,new_confirmation_opened=0)
        physical(score_input,OUT,"replicated",("odd_aligned",),PARITY_REFERENCES,STAGES)
        combined_hash = digest(path)
    save(OUT,replicates=receipts,combined_leads_sha256=combined_hash,code=digest(Path(__file__)),
         scoring=digest(ROOT/"score_context.py"),no_held_selection=True)



if __name__=="__main__":
    run()
