"""Recalculate the matched-modality headline and verify immutable forecast and score artifacts."""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from acquire_poitiers import HERE, sha_file, write
from audit_modality_gap import OUT as ATTRIBUTION
from matched_modality import ISSUE, OUT, TARGET, paths, validate
from register_modality import REGISTER
from run_innovations import read_json


def main():
    forecast, target = paths()
    bound = validate(forecast)
    assert read_json(TARGET)["tensor"] == sha_file(target)
    assert bound["files"] == 16 and bound["windows"] == 64
    for folder in (OUT, ATTRIBUTION):
        claim = read_json(folder/"receipt.json")
        assert all(sha_file(folder/k)==d for k,d in claim["products"].items())
    scores = read_json(OUT/"receipt.json")
    assert scores["issue"] == sha_file(ISSUE) and scores["target"] == sha_file(TARGET)
    assert scores["native_denoises"] == 256
    assert scores["exact_other_original_overlap"] == 0
    lead = pd.read_csv(OUT/"physical_leads.csv.gz")
    assert len(lead) == scores["lead_rows"]
    groups = ["file","origin","rate","seed","arm"]
    assert not lead.duplicated([*groups,"lead"]).any()
    assert lead.groupby(groups).lead.agg(lambda q: set(q)==set(range(1,21))).all()
    by_file = lead.groupby(["file","arm"]).mse.mean().unstack()
    stats = pd.read_csv(OUT/"paired.csv")
    expected = stats.query('seed==0 and rate==0 and regime=="all_20" and metric=="mse" and arm=="full"').set_index("reference")
    compare = 100*(1-by_file.full.mean()/by_file[expected.index].mean())
    np.testing.assert_allclose(expected.effect_pct,compare.reindex(expected.index),atol=1e-6,rtol=0)
    png = {p.name:list(Image.open(p).size) for p in sorted(OUT.glob("*.png"))}
    assert len(png) == 4 and all(w==[1500,600] for w in png.values())
    write(HERE/"modality_verified.json",dict(code=sha_file(Path(__file__)), registration=sha_file(REGISTER),
          score=sha_file(OUT/"receipt.json"), attribution=sha_file(ATTRIBUTION/"receipt.json"),
          files=16, complete_leads=20, verified_contrasts=len(compare), figures=png))


if __name__ == "__main__":
    main()
