"""Register common raw boundaries on existing cylinder training originals, using metadata."""

import json
from pathlib import Path

import pandas as pd

from audit_coverage import write
from dataset_v5 import ROOT
from fit_phase import save, trusted
from kinematics_data import digest

from fit_coverage import HERE, OUT as FIT

OUT = HERE / "next_clock_registration"


def run():
    source_file = ROOT / "reservation.json"
    cache_file = ROOT / "sim_fit_cache.json"
    source = json.loads(source_file.read_text())["panels"]["sim_fit"]
    cached = json.loads(cache_file.read_text())
    trusted(FIT, "selected_source.csv")
    names = set(pd.read_csv(FIT / "selected_source.csv").query('domain=="numerical_cylinder"').file)
    sources = [r for r in source if r["domain"] == "numerical_cylinder" and r["file"] in names]
    assert len(sources) == len(names) == 4
    previous = {(r["file"], r["rate"]): r for r in cached["records"]
                if r["domain"] == "numerical_cylinder" and r["file"] in names}
    rows = []
    for r in sorted(sources, key=lambda v:v["file"]):
        stride, n = r["stride"], r["dims"][0]
        assert set(r["rates"]) == {1, 2}
        minimum, maximum = 38, int((n - 1) // stride - 40)
        assert maximum > minimum
        maximum -= maximum % 2
        ends = [minimum + 2 * round(j * (maximum-minimum) / 6) for j in range(4)]
        assert len(set(ends)) == 4
        for k, end in enumerate(ends):
            clock = end * stride
            for rate in (1, 2):
                old = previous[(r["file"], rate)]
                assert abs(r["dt"] * rate - old["dt"]) < 1e-12
                origin = end // rate - 19
                assert origin >= 0 and (origin+39)*rate*stride < n
                rows.append(dict(file=r["file"], boundary_rank=k, raw_boundary=clock, rate=rate,
                                 dt=old["dt"], origin=origin, native_budget=4,
                                 cache_reuse_at_exact_start=origin in old["origins"],
                                 old_source_cache_sha256=old["sha256"]))
    table = pd.DataFrame(rows)
    assert table.groupby(["file","raw_boundary"]).rate.nunique().eq(2).all()
    table["native_budget"] = table.native_budget.where(~table.cache_reuse_at_exact_start, 0)
    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / "registered.csv", index=False)
    save(OUT, code=digest(Path(__file__)), protocol=digest(HERE / "NEXT_CLOCK.md"),
         manifest=digest(source_file), cache_manifest=digest(cache_file),
         selected_source=digest(FIT / "selected_source.csv"), files=len(names), paired_boundaries=len(table)//2,
         future_maximum_native_denoises=int(table.native_budget.sum()), actual_new_native_denoises=0,
         newly_read_velocities=0, confirmation_opened=0)
    print(table.groupby("rate").agg(windows=("rate","size"), cached=("cache_reuse_at_exact_start","sum"),
                                   future_max_denoises=("native_budget","sum")).to_string())


if __name__ == "__main__":
    run()
