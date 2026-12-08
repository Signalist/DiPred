"""Inventory unregistered initial conditions on the existing source files."""

from coverage_design import ARCH, HERE, OUT as REGISTERED

import numpy as np
import pandas as pd
import h5py

from fit_phase import save, trusted
from kinematics_data import digest

OUT = HERE/"source_inventory"


def run():
    trusted(REGISTERED,"source_clock.csv")
    training = pd.read_csv(REGISTERED/"source_clock.csv")
    held = pd.read_csv(REGISTERED/"held_clock.csv")
    assert set(training.file).isdisjoint(held.file)
    a = []
    for name,t in training.groupby("file"):
        path = ARCH/"data"/"train"/name
        with h5py.File(path,"r") as f:
            grid = f["t1_fields/velocity"].shape
            time = np.asarray(f["dimensions/time"])
            assert grid[1:]==(200,512,128,2) and time.ndim==1
            assert int(f.attrs["Rayleigh"])==int(t.rayleigh.iloc[0])
            assert np.isclose(f.attrs["Prandtl"],t.prandtl.iloc[0])
        original_slots = set(t.member)
        reserved = sorted(set(range(grid[0]))-original_slots)
        span = time[39:]-time[19:-20]
        a.extend(dict(file=name,rayleigh=t.rayleigh.iloc[0],prandtl=t.prandtl.iloc[0],
                      original_members=grid[0],registered_members=len(original_slots),
                      canonical_member_slot=k,registered=(k in original_slots),
                      horizon_min=span.min(),horizon_max=span.max()) for k in range(grid[0]))
        assert len(reserved)==grid[0]-len(original_slots)
    OUT.mkdir(exist_ok=True)
    pd.DataFrame(a).to_csv(OUT/"source_member_slots.csv",index=False)
    save(OUT,code=digest(HERE/"inventory_source.py"),registered=digest(REGISTERED/"receipt.json"),
         protocol="metadata only from known training originals, no new velocity reads",
         upstream_usage_unverified=True,new_confirmation_opened=0,new_native_denoises=0)


if __name__=="__main__":
    run()
