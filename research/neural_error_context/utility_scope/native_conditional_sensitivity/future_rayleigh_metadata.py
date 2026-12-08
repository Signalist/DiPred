"""Inspect unassigned Rayleigh–Bénard metadata without reading any velocity."""

from pathlib import Path
import hashlib
import json
import os

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REGISTER = HERE.parent/"cohorts"/"rayleigh"
ARCHIVE = Path(os.environ.get("DIPRED_WELL_RBC",
    "/cpfs01/projects-HDD/cfff-3469a2cbe57f_HDD/public/PDE-all-benchmark/TheWell/rayleigh_benard"))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run():
    prior = json.loads((REGISTER/"reservation.json").read_text())
    assigned = {x["file"] for x in prior["records"]}
    held = set(prior["unassigned_original_files"])
    assert assigned.isdisjoint(held)
    content = pd.read_csv(REGISTER/"cohort_files.csv")
    text = (REGISTER/"cohort_files.csv").read_text()
    assert not any(name in text for name in held)
    pub = ARCHIVE/"data"/"test"
    seen = {p.name for p in pub.glob("*.hdf5")}
    assert seen==assigned|held
    data = []
    for name in sorted(held):
        file = pub/name
        with h5py.File(file,"r") as q:
            time = q["dimensions/time"][...]
            x = q["dimensions/x"][...]
            y = q["dimensions/y"][...]
            shape = q["t1_fields/velocity"].shape
            assert len(shape)==5 and shape[1:]==(len(time),len(x),len(y),2)
            dt = np.diff(time)
            assert np.all(dt>0)
            offsets = time[39:]-time[19:-20]
            data.append(dict(file=name,rayleigh=float(q.attrs["Rayleigh"]),prandtl=float(q.attrs["Prandtl"]),
                members=shape[0],eligible_starts_per_member=shape[1]-39,time_len=len(time),
                dx=(x[-1]-x[0])/(len(x)-1),dy=(y[-1]-y[0])/(len(y)-1),
                step_min=dt.min(),step_median=np.median(dt),step_max=dt.max(),
                horizon_min=offsets.min(),horizon_max=offsets.max(),time_sha=sha(time.tobytes())))
    out = HERE/"future_metadata"
    out.mkdir(exist_ok=True)
    pd.DataFrame(data).to_csv(out/"existing_unassigned.csv",index=False)
    record = dict(archive_relative="data/test",files=len(data),comparison_registered_files=len(content),
                  velocity_read=False,independent_upstream_training_unverified=True,
                  physics_tags_used=["Rayleigh","Prandtl","dx","dy","native irregular time vector"],
                  prior_metadata=sha((REGISTER/"reservation.json").read_bytes()),
                  prior_consumed_roster=sha((REGISTER/"cohort_files.csv").read_bytes()),
                  code=sha(Path(__file__).read_bytes()),
                  products={"existing_unassigned.csv":sha((out/"existing_unassigned.csv").read_bytes())})
    (out/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    run()
