"""Repair only the two archived repeat CSV seed fields, preserving all numeric scores."""

import csv
import gzip
import io
import json
from pathlib import Path

from stage_refinement_fields import filestamp


HERE=Path(__file__).resolve().parent
ROOT=HERE/"resolution_repeat"


def update(path,seed):
    receipt=path.parent/"receipt.json"
    proof=json.loads(receipt.read_text())
    assert filestamp(path)==proof["products"][path.name]
    original=filestamp(path)
    scratch=path.with_suffix(".gz.tmp")
    num=0
    values=set()
    with gzip.open(path,"rt",newline="") as f, scratch.open("wb") as disk:
        source=csv.reader(f)
        fields=next(source)
        at=fields.index("seed")
        with gzip.GzipFile(filename="",mode="wb",fileobj=disk,mtime=0) as compressed:
            with io.TextIOWrapper(compressed,encoding="utf-8",newline="") as output:
                sink=csv.writer(output,lineterminator="\n")
                sink.writerow(fields)
                for row in source:
                    values.add(row[at])
                    row[at]=str(seed)
                    num+=1
                    sink.writerow(row)
    assert values in ({"42"},{str(seed)})
    if values=={str(seed)}:
        scratch.unlink()
        return dict(path=str(path.relative_to(HERE)),rows=num,original=original,updated=original)
    scratch.replace(path)
    proof["products"][path.name]=filestamp(path)
    proof["seed_label_receipt"]="../seed_label_migration.json" if path.parent.parent==ROOT else "../../seed_label_migration.json"
    receipt.write_text(json.dumps(proof,sort_keys=True,indent=2)+"\n")
    return dict(path=str(path.relative_to(HERE)),rows=num,original=original,updated=filestamp(path))


def run():
    changes=[]
    for seed in (7,109):
        group=ROOT/str(seed)
        description=json.loads((group/"receipt.json").read_text())
        assert description["seed"]==seed
        for fold in (0,1,2):
            p=group/str(fold)
            for model in p.glob("*/receipt.json"):
                assert json.loads(model.read_text())["seed"]==seed
            changes.append(update(p/"leads.csv.gz",seed))
        changes.append(update(group/"physical_leads.csv.gz",seed))
    log=ROOT/"seed_label_migration.json"
    if not log.exists():
        log.write_text(json.dumps(dict(code=filestamp(__file__),canonical_trainer=filestamp(HERE/"matched_training.py"),
                     corrected_column="seed",changed_model_weights=False,changed_physical_values=False,
                     records=changes),sort_keys=True,indent=2)+"\n")
    print("Seed labels verified for repeat source and held rows",sum(a["rows"] for a in changes),flush=True)


if __name__=="__main__":
    run()
