"""Commit the legal stage directions before the direction scorer reads any targets."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file
from audit_direction import time_derivative
from fit_horizon_state import save_receipt, verify
from hidden_cache import tensor_keys
from issue import Native
from measured_replay import observations
from pilot_response import OUTPUT_STAGE, STAGES
from ridge_data import FOLDS
from state_data import CHECKPOINT
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "issued_panel"
TAG = "measured_original"
BLOCK = 5
NAMES = ("full_response", "within_block", "cross_block", "probe", "stage_change", "space_shift")
KEYS = ["file", "group", "rate", "boundary"]


def stage_response(native, past, validate=False):
    net = native.net.net
    original = net.forward
    stages, saved = [], {}

    def trace(x, labels, condition):
        stage = int(labels[0])
        assert labels.eq(stage).all()
        stages.append(stage)
        if stage != OUTPUT_STAGE:
            pred = original(x, labels, condition)
            if stage == 0:
                saved["final"] = pred.detach()
            return pred
        with torch.enable_grad():
            z = x.detach().requires_grad_(True)
            pred = original(z, labels, condition)
            clean = pred.detach()
            probe = time_derivative(clean)
            length = probe.square().sum((1, 2, 3, 4), keepdim=True).sqrt()
            assert length.min() > 1e-8
            probe = probe / length
            full, within = torch.zeros_like(z), torch.zeros_like(z)
            torch.cuda.synchronize()
            start = perf_counter()
            count = clean.shape[2] // BLOCK
            for i in range(count):
                lead = slice(i*BLOCK, (i+1)*BLOCK)
                pulse = torch.zeros_like(clean)
                pulse[:, :, lead] = probe[:, :, lead]
                grad, = torch.autograd.grad(pred, z, pulse, retain_graph=validate or i+1<count)
                full += grad
                within[:, :, lead] = grad[:, :, lead]
            torch.cuda.synchronize()
            saved["reverse_ms"] = 1000 * (perf_counter() - start)
            if validate:
                exact, = torch.autograd.grad(pred, z, probe)
                torch.testing.assert_close(exact, full, rtol=5e-4, atol=1e-7)
            saved.update(clean=clean, probe=probe, full=full, within=within)
            return clean

    assert "forward" not in net.__dict__
    net.forward = trace
    try:
        output = native(past)
    finally:
        del net.forward
    assert stages == list(STAGES) and all(x.grad is None for x in net.parameters())
    scale = native.std
    full = saved["full"] * scale
    within = saved["within"] * scale
    return output, dict(full_response=full, within_block=within, cross_block=full-within,
                        probe=saved["probe"]*scale, stage_change=(saved["final"]-saved["clean"])*scale,
                        space_shift=full.roll(full.shape[-1]//4,-1)), saved["reverse_ms"]


def legal_roster(view):
    x = view["x"]
    rows = view["rows"][KEYS].copy()
    assert rows.index.tolist() == list(range(len(x)))
    rows["past_sha256"] = tensor_keys(x)
    rows["terminal_sha256"] = tensor_keys(x[:, :, -1:])
    rows["fold"] = rows.group.map({g:i for i,groups in enumerate(FOLDS) for g in groups})
    assert rows.fold.notna().all() and not rows.duplicated(KEYS).any()
    unique = (~rows.past_sha256.duplicated()).to_numpy()
    rows["content_unique"] = unique
    same_terminal = rows.groupby("terminal_sha256").file.transform("nunique")
    rows["terminal_shared_across_files"] = same_terminal.gt(1)
    return rows


def accepted():
    receipt = verify(OUT)
    path = CACHE / receipt["tensor_cache"]
    assert receipt["tensor_sha256"] == sha_file(path)
    assert receipt["code"] == sha_file(__file__)
    assert receipt["protocol"] == sha_file(ROOT / "DIRECTION_PROTOCOL.md")
    assert receipt["future_target_reads"] == receipt["new_confirmation_opened"] == 0
    archive = torch.load(path, map_location="cpu", weights_only=True)
    assert set(archive) == {"native", *NAMES}
    rows = pd.read_csv(OUT / "windows.csv")
    assert tuple(archive["native"].shape) == (len(rows), 2, 20, 32, 64)
    assert all(t.shape == archive["native"].shape and t.isfinite().all() for t in archive.values())
    return archive, rows, receipt


def run(batch_size):
    if (OUT / "receipt.json").is_file():
        _, rows, note = accepted()
        print(f"Verified existing {len(rows)} issued windows, {note['new_native_denoises']} calls by window.")
        return
    panels, data = observations()
    view = panels[TAG]
    rows = legal_roster(view)
    pick = rows.index[rows.content_unique].tolist()
    assert len(pick) > 4 and not rows.terminal_shared_across_files.any()
    native = Native()
    fields, timing, checks = [], [], []
    for n, start in enumerate(range(0, len(pick), batch_size)):
        ids = pick[start:start+batch_size]
        past = view["x"][ids].cuda().contiguous()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        memory = torch.cuda.memory_allocated()
        tick = perf_counter()
        point, values, reverse_ms = stage_response(native, past, validate=n==0)
        torch.cuda.synchronize()
        elapsed = 1000 * (perf_counter()-tick)
        fixed = view["refs"]["native"][ids].to(point)
        parity = (point-fixed).square().mean((1, 2, 3, 4)).sqrt()
        assert parity.max() < 2e-4 and all(x.isfinite().all() for x in values.values())
        checks.extend(dict(source_row=i, batch=n, native_rms_m_s=float(d)) for i,d in zip(ids,parity))
        fields.append({k: v.cpu() for k,v in {"native":point, **values}.items()})
        timing.append(dict(batch=n,windows=len(ids),reverse_passes=5 if n==0 else 4,
                           four_pass_reverse_ms=reverse_ms,with_instrumentation_ms=elapsed,
                           peak_extra_mib=(torch.cuda.max_memory_allocated()-memory)/2**20))
        print(f"Issued {sum(t['windows'] for t in timing)}/{len(pick)} windows, max native RMS {parity.max():.3g}",flush=True)
    tensors = {k:torch.cat([s[k] for s in fields]) for k in fields[0]}
    torch.testing.assert_close(tensors["full_response"], tensors["within_block"]+tensors["cross_block"],
                               rtol=2e-5,atol=1e-8)
    protocol, code = sha_file(ROOT/"DIRECTION_PROTOCOL.md"), sha_file(__file__)
    path = CACHE / f"native-direction-panel-{protocol[:12]}-{code[:12]}.pt"
    temporary = path.with_suffix(".partial")
    torch.save(tensors,temporary)
    temporary.replace(path)
    OUT.mkdir(exist_ok=True)
    rows.assign(source_row=rows.index).to_csv(OUT/"roster.csv",index=False)
    rows.loc[pick].join(pd.DataFrame(checks).set_index("source_row")).to_csv(OUT/"windows.csv",index=False)
    pd.DataFrame(timing).to_csv(OUT/"runtime.csv",index=False)
    save_receipt(OUT,"receipt.json", code=code,protocol=protocol,observations=data,scope=TAG,
                 checkpoint=sha_file(CHECKPOINT),tensor_cache=path.name,tensor_sha256=sha_file(path),
                 stages=STAGES,derivative_stage=OUTPUT_STAGE,leads_per_block=BLOCK,
                 windows=len(pick),new_native_denoises=len(pick)*len(STAGES),
                 native_batch_calls=len(timing)*len(STAGES),reverse_passes=sum(t["reverse_passes"] for t in timing),
                 derivative_linearity_verified=True, future_target_reads=0,new_confirmation_opened=0)
    accepted()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch",type=int,default=8)
    opts = parser.parse_args()
    if opts.batch <= 0:
        parser.error("Batch size must be positive.")
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(opts.batch)
