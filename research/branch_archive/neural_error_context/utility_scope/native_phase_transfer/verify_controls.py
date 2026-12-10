"""Audit exact window separation and the support of the matched feature controls."""

from phase_regime_data import ROOT, load, level, pool

import numpy as np
import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE
from fit_phase import save, trusted
from history_basis import native_defaults
from kinematics_data import device, digest

OUT = ROOT/"control_audit"


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    fixed = trusted(COVERAGE,"roster.csv.gz")
    table = pd.read_csv(COVERAGE/"roster.csv.gz")
    rows,d,_,identity = load()
    assert table.input_sha256.tolist()==rows.input_sha256.tolist()
    assert table.target_sha256.tolist()==rows.target_sha256.tolist()
    source = rows.phase.eq("fit")
    fit = set(zip(rows[source].domain,rows[source].file))
    held = set(zip(rows[~source].domain,rows[~source].file))
    assert fit.isdisjoint(held)
    values = []
    for offset in range(0,len(rows),40):
        s = slice(offset,offset+40)
        x,n,h,e = (pool(d[k][s].cuda()) for k in ("x","native","strict_history","error"))
        phase,trend = n-level(n),h-level(h)
        shifted = phase.roll(7,dims=2)
        a,b = (torch.fft.rfft(q.double(),dim=2).abs() for q in (phase,shifted))
        spectrum = (a-b).abs().flatten(1).amax(1)
        observed_motion = x[:,:,-5:].diff(dim=2)
        t = (trend.square().sum((1,2)).sqrt()<=1e-10)&(phase.square().sum((1,2)).sqrt()>1e-10)
        m = (observed_motion.square().sum(1).sqrt()<=1e-10)&(e.square().sum(1).sqrt()>1e-10)
        values.append(rows.iloc[s][["phase","domain","panel","file","origin"]].reset_index(drop=True).assign(
            nonzero_phase_fallback_sites=t.sum((1,2)).cpu().numpy(),
            nonzero_motion_fallback_sites=m.sum((1,2,3)).cpu().numpy(),
            frequency_magnitude_max_error=spectrum.cpu().numpy()))
    result = pd.concat(values,ignore_index=True)
    assert np.isfinite(result.frequency_magnitude_max_error).all()
    result.to_csv(OUT/"checks.csv",index=False)
    stats = result.groupby(["phase","domain","panel"]).agg(
        examples=("file","size"),
        nonzero_phase_fallback_sites=("nonzero_phase_fallback_sites","sum"),
        nonzero_motion_fallback_sites=("nonzero_motion_fallback_sites","sum"),
        frequency_magnitude_max_error=("frequency_magnitude_max_error","max"))
    stats.to_csv(OUT/"summary.csv")
    save(OUT,code=digest(ROOT/"verify_controls.py"),coverage=digest(COVERAGE/"receipt.json"),inputs=identity,
         anchor=fixed["anchor"],original_sources_disjoint=True,new_native_denoises=0)
    print(stats.to_string())


if __name__=="__main__":
    device()
    native_defaults()
    run()
