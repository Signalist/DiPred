"""Read the reverse derivative from a native stage and retain exact rollout semantics."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_direction import time_derivative
from fit_horizon_state import save_receipt
from hidden_cache import tensor_keys
from issue import Native
from measured_replay import observations
from score_external import GZIP
from state_data import CHECKPOINT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
STAGES = (99,66,33,0)
OUTPUT_STAGE = 33
PROBE_LEAD = 5


def trace(native, past):
    net = native.net.net
    steps, selected = [], {}
    original = net.forward

    def same_stage(x, t, condition):
        stage = int(t[0])
        assert t.eq(stage).all()
        steps.append(stage)
        if stage != OUTPUT_STAGE:
            return original(x,t,condition)
        with torch.enable_grad():
            z = x.detach().requires_grad_(True)
            clean = original(z,t,condition)
            pulse = torch.zeros_like(clean)
            velocity = time_derivative(clean.detach())[:, :, PROBE_LEAD-1]
            length = velocity.square().sum((1,2,3),keepdim=True).sqrt()
            assert length.min()>1e-8
            pulse[:, :, PROBE_LEAD-1] = velocity/length
            torch.cuda.synchronize()
            start = perf_counter()
            response, = torch.autograd.grad((clean*pulse).sum(), z)
            torch.cuda.synchronize()
            selected.update(response=response.detach(),elapsed=1000*(perf_counter()-start))
            return clean.detach()

    assert "forward" not in net.__dict__
    net.forward = same_stage
    try:
        prediction = native(past)
    finally:
        del net.forward
    assert steps == list(STAGES)
    assert not any(p.grad is not None for p in net.parameters())
    return prediction,selected["response"],selected["elapsed"]


def run():
    panels,identity = observations()
    dev = panels["measured_original"]
    roster = dev["rows"].sort_values(["group","file","rate","boundary"])
    candidates = roster.groupby("group").file.first()
    files = candidates.iloc[[0,-1]].tolist()
    indices = (roster[roster.file.isin(files)].groupby(["file","rate"]).head(1)).index.tolist()
    assert len(indices)==4
    past = dev["x"][indices].cuda().contiguous()
    native = Native()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    initial_memory = torch.cuda.memory_allocated()
    start = perf_counter()
    issued, change, derivative_ms = trace(native,past)
    torch.cuda.synchronize()
    total_ms = 1000*(perf_counter()-start)
    peak_extra = (torch.cuda.max_memory_allocated()-initial_memory)/2**20
    fixed = dev["refs"]["native"][indices].to(issued)
    parity = (issued-fixed).square().mean((1,2,3,4)).sqrt().cpu().numpy()
    assert np.isfinite(parity).all() and max(parity)<2e-4
    lead_energy = change.double().square().sum((1,3,4))
    share = lead_energy/lead_energy.sum(1,keepdim=True)
    assert share.isfinite().all() and lead_energy.min()>0
    meta = roster.loc[indices,["file","group","boundary","rate"]].reset_index(drop=True)
    windows = meta.assign(native_rms_m_s=parity,probe_lead=PROBE_LEAD,
                          response_outside_probe_share=(1-share[:,PROBE_LEAD-1]).cpu().numpy(),
                          observed_sha256=tensor_keys(past))
    details = meta.loc[meta.index.repeat(20)].reset_index(drop=True)
    details["lead"] = np.tile(np.arange(1,21),len(meta))
    details["response_energy"] = lead_energy.flatten().cpu().numpy()
    details["response_energy_share"] = share.flatten().cpu().numpy()
    out = ROOT/"pilot"
    out.mkdir(exist_ok=True)
    windows.to_csv(out/"windows.csv",index=False)
    details.to_csv(out/"response_by_lead.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",code=sha_file(Path(__file__)),protocol=sha_file(ROOT/"PROTOCOL.md"),
                 checkpoint=sha_file(CHECKPOINT),observations=identity,stages=STAGES,probe_lead=PROBE_LEAD,
                 derivative_stage=OUTPUT_STAGE,window_denoises=len(indices)*len(STAGES),
                 derivative_backward_passes=1,native_batch_calls=len(STAGES),
                 batch_derivative_ms=derivative_ms,batch_total_ms=total_ms,peak_delta_mib=peak_extra,
                 future_target_reads=0,new_confirmation_opened=0)
    print(windows.drop(columns="observed_sha256").round(6).to_string(index=False),flush=True)
    print(f"Four native calls for four windows, one batched derivative, {derivative_ms:.2f} ms in reverse pass.",
          flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
