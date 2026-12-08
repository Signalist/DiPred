"""Check archive integrity and full registered lead coverage of the axis experiment."""

import json

from PIL import Image
import pandas as pd

from audit_direction import HERE, OUT, SEEDS
from stage_refinement_fields import filestamp


def verify():
    for receipt in sorted(OUT.rglob("receipt.json")):
        note = json.loads(receipt.read_text())
        assert note["new_native_denoises"] == note["new_confirmation_opened"] == 0
        for rel, stamp in note["products"].items():
            assert filestamp(receipt.parent/rel) == stamp, (receipt, rel)
    fits = sorted(OUT.glob("*/*/crossfit_moments.csv"))
    assert len(fits) == 12
    source = set()
    seen = set()
    for path in fits:
        record = json.loads((path.parent/"receipt.json").read_text())
        assert record["held_previous_parity"]
        assert record["code"] == filestamp(HERE/"audit_direction.py")
        group = pd.read_csv(path)
        assert group.group.eq(group.excluded_group).all()
        assert len(record["calibration"]) == 4
        assert all(0 <= v <= 1 for x in record["calibration"].values() for row in x for v in row)
        source |= set(group.file)
        seen.add((record["seed"],record["fold"]))
    assert len(source) == 15
    assert seen == {(s,j) for s in SEEDS for j in range(4)}
    old = OUT/"poitiers"
    note = json.loads((old/"score"/"receipt.json").read_text())
    assert note["locked_issue"] == filestamp(old/"receipt.json")
    assert all(filestamp(old/k)==v for k,v in note["point_tables"].items())
    curves = pd.read_csv(OUT/"figures"/"physical_curves.csv")
    k = ["panel","rate","arm"]
    assert set(curves.lead)==set(range(1,21)) and curves.groupby(k).lead.size().eq(20).all()
    assert curves.groupby(["panel","rate"]).ngroups == 5
    figs = sorted((OUT/"figures").glob("*.png"))
    assert len(figs) == 10 and all(Image.open(f).size == (1500,600) for f in figs)
    checks = dict(fit_groups=len(fits),training_originals=len(source),seeds=list(SEEDS),
                  held_windows_per_seed=96,old_poitiers_windows=35,lead_figures=len(figs),
                  reissued_native_denoises=0,new_confirmation_opened=0,
                  receipts_checked=len(list(OUT.rglob("receipt.json"))),
                  hashes={x.name:filestamp(x) for x in sorted(HERE.glob("*.py"))})
    (HERE/"verification.json").write_text(json.dumps(checks,indent=2,sort_keys=True)+"\n")
    print(json.dumps(checks,sort_keys=True),flush=True)


if __name__=="__main__":
    verify()
