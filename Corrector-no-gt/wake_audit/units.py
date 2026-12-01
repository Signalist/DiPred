"""Describe nominal acquisition and verification in independently reported physical units."""
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
OUT=ROOT/"results"


def build():
    rows=[]
    def add(domain,tag,file,dt,steps,f,meaning,ur=None):
        for s in steps:
            for span,seconds in [("observed_history",19*dt*s),("indexed_200",200*dt*s),
                                 ("shared_instants_end",20 if domain=="VIV" else 4)]:
                rows.append(dict(domain=domain,role=tag,file=file,stride=s,span=span,seconds=seconds,
                                 reference_frequency_hz=f,reference_kind=meaning,reference_cycles=seconds*f,
                                 advection_times=seconds*f*ur if ur else ""))
    for tag in ("forced_fit","forced_dev","forced_test"):
        source=json.loads((ROOT.parent/"complement/results"/("data_"+tag+".json")).read_text())
        for r in source:
            # Published controlled-cylinder filenames encode forced oscillation frequency.
            hz=float(Path(r["file"]).stem.split("_")[1])
            add(r["domain"],tag,r["file"],r["dt"],[1,2,4,8,16],hz,"prescribed forcing")
    for r in json.loads((OUT/"catalog.json").read_text())["files"]:
        add("VIV",r["role"],r["file"],.1,[1,2,4],.421,"structural natural frequency",int(r["case"])/100.)
    with (OUT/"physical_units.csv").open("w") as stream:
        w=csv.DictWriter(stream,rows[0].keys(),lineterminator="\n");w.writeheader();w.writerows(rows)

if __name__=="__main__":build()
