"""Read issued physical predictions, score every lead, and audit label access."""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from research.observable_dynamics.shared import Shared
from research.residual_autoresearch.window import Foundation
from research.temporal_residual.data import correction, panel
from research.temporal_residual.evaluation import fingerprint, origins
from research.temporal_residual.neural import FrameHead
from .cl_model import CLHead, SCALE, frames, gram
from .cl_source import CACHE, evaluation_block, foundation_tape, frozen_native, frozen_simple, save_atomic

EVAL = CACHE / "evaluations"
BASELINES = ("Backbone", "SimpleRes", "Strong")
CODES = ("legal", "oracle-first-frame", "oracle-first-window", "oracle-interval", "oracle-every-frame",
         "shuffle", "reverse", "mismatch-trajectory", "mismatch-same-lead", "state-reset")


def slices(x):
    return torch.cat(x, dim=2)


def mse(x):
    return x.square().mean((-1, -2))


def diagnostics(q, y, s):
    q, y, s = (x.double() for x in (q, y, s))
    e = q - y
    avg = e.mean(dim=2, keepdim=True)
    evar = e - avg
    qd, yd = (x - x.mean(dim=2, keepdim=True) for x in (q, y))
    qk, yk = (torch.fft.fft(x, dim=2, norm="ortho") for x in (qd, yd))
    amp = mse((qk.abs() - yk.abs()).square().mean(dim=2, keepdim=True).sqrt()).squeeze(2)
    dynamic = mse(evar)
    cross = (qk * yk.conj()).real
    angle = cross / (qk.abs() * yk.abs()).clamp_min(1e-24)
    angle = torch.where(qk.abs() > .01 * yk.abs(), angle.clamp(-1,1), 0.)
    truth_energy = yk.abs().square()
    phase_alignment = ((1 - angle) * truth_energy).sum((2,3,4)) / truth_energy.sum((2,3,4)).clamp_min(1e-24)
    spectral = (qk - yk).abs().square().mean((-1, -2))
    freq = torch.fft.fftfreq(q.shape[2],device=q.device).abs()
    low = (freq > 0) & (freq <= .15)
    high_time = freq > .15
    low_band = spectral[...,low].sum(-1) / len(freq)
    high_band = spectral[...,high_time].sum(-1) / len(freq)
    rk = torch.fft.rfft2(e, norm="ortho")
    fy = torch.fft.fftfreq(e.shape[-2], device=e.device)[:, None]
    fx = torch.fft.rfftfreq(e.shape[-1], device=e.device)[None, :]
    weights = (1 + (fx > 0) * (fx < .5)).to(rk.real.dtype)
    high = (rk.abs().square() * (fy.square() + fx.square() >= .125**2) * weights).sum((-1, -2))
    window = dict(mean_mse=mse(avg).squeeze(2), dynamic_mse=dynamic.mean(2),
                  physical_mse=mse(e).mean(2), relative_l2=(mse(e).sum(2) / mse(y).sum(2).clamp_min(1e-24)).sqrt(),
                  residual_reduction=1 - mse(e).mean(2) / mse(s-y).mean(2).clamp_min(1e-24),
                  fluctuation_ratio=mse(qd).mean(2) / mse(yd).mean(2).clamp_min(1e-24),
                  increment_ratio=mse(q.diff(dim=2)).mean(2)/mse(y.diff(dim=2)).mean(2).clamp_min(1e-24),
                  dynamic_amplitude=amp, dynamic_phase=(dynamic.mean(2) - amp).clamp_min(0),
                  phase_alignment_error=phase_alignment,
                  temporal_spectral=spectral.mean(2), temporal_low_band=low_band,
                  temporal_high_band=high_band, within_window_increment=mse(e.diff(dim=2)).mean(2))
    frame = dict(physical_mse=mse(e), dynamic_mse=dynamic,
                 relative_l2=(mse(e) / mse(y).clamp_min(1e-24)).sqrt(),
                 residual_reduction=1-mse(e)/mse(s-y).clamp_min(1e-24),
                 spatial_high=high / (e.shape[-2]*e.shape[-1]),
                 fluctuation_pred=mse(qd), fluctuation_true=mse(yd))
    return frame, window


def latent_metrics(z, e):
    e = frames(e)
    g = gram(z)
    label = gram(e)
    centered = z - z.mean(1, keepdim=True)
    sigma = torch.linalg.svdvals(centered.double())
    p = sigma / sigma.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    zn = F.normalize(z, dim=-1)
    proxy = F.normalize(e, dim=-1)
    return dict(gram_mse=(g-label).square().mean((1, 2)),
                effective_rank=(-(p * p.clamp_min(1e-24).log()).sum(-1)).exp(),
                adjacent_similarity=(zn[:, :-1]*zn[:, 1:]).sum(-1).mean(-1),
                target_adjacent_similarity=(proxy[:, :-1]*proxy[:, 1:]).sum(-1).mean(-1)),g,label


def open_run(cp, seed, baseline):
    if baseline:
        return None, {"seed": seed, "stage": "baseline", "arm": {"method": baseline, "weight": 0}, "parameter_count": 0}
    saved = torch.load(cp, map_location="cpu")
    info = saved["config"]
    if info["stage"] == "reproduction":
        net = FrameHead(info["arm"]["variant"].split("-")[-1]).cuda().eval()
    else:
        net = CLHead(info["arm"]["features"], stage_grouped=info.get("stage_grouped", False)).cuda().eval()
    net.load_state_dict(saved["weights"])
    return net, info


def oracle_state(mode, state, j, residual):
    if mode == "oracle-every-frame":
        b, _, t, _, _ = residual.shape
        z = residual.transpose(1,2).flatten(0,1)
        return F.adaptive_avg_pool2d(z, (2, 3)).flatten(1).view(b,t,-1) / SCALE
    if j == 0 or (mode == "oracle-interval" and j % 3 == 0):
        observed = residual[:, :, :1] if mode == "oracle-first-frame" else residual
        return F.adaptive_avg_pool2d(observed.mean(2), (2, 3)).flatten(1) / SCALE
    return state


@torch.no_grad()
def evaluate(checkpoint, role, task, *, seed=42, baseline=None, label_lock=None, diagnostic="legal", batch_size=10, leads=None):
    if role in ("test", "cylinder") and (label_lock is None or not label_lock.is_file()):
        raise ValueError("Historical tests require an immutable source selection receipt")
    normal_horizon = 20 if task=="A" else 180
    leads = normal_horizon if leads is None else leads
    if (leads not in (20,180,360) or (leads==360 and task!="B") or
            (leads!=normal_horizon and leads!=360) or (baseline=="Strong" and leads==360)):
        raise ValueError("Task A: 20; B: 180 or 360; Task C: 180. The historical Strong arm is defined only through 180.")
    horizon = leads // 20
    eid = baseline + "-" + str(seed) if baseline else checkpoint.stem
    suffix = "" if leads == normal_horizon else f"-h{leads}"
    dest = EVAL / f"{eid}-{role}-{task}-{diagnostic}{suffix}.pt"
    if dest.exists():
        short_dest=EVAL/f"{eid}-{role}-{task}-{diagnostic}.pt"
        if leads==360 and diagnostic=="legal" and not short_dest.exists():
            evaluate(checkpoint,role,task,seed=seed,baseline=baseline,label_lock=label_lock,
                     diagnostic=diagnostic,batch_size=batch_size,leads=180)
        return dest
    registered_a = diagnostic == "registered-short" and task == "A"
    if not registered_a and diagnostic != "legal" and (task != "B" or baseline is not None):
        raise ValueError("Only trained B heads support interventions")
    net, info = open_run(checkpoint, seed, baseline)
    seed = info["seed"]
    native = frozen_native()
    before = native.calls
    sr = None if baseline == "Backbone" else frozen_simple(seed)
    strong_b = Foundation("unobserved", seed, native) if baseline == "Strong" and task == "B" else None
    strong_c = Shared("spectral-plain",seed,native) if baseline == "Strong" and task != "B" else None
    if registered_a:
        short_h, _, short_y, meta = panel(role)
    else:
        meta = origins(role)
    if info.get("held_out") is not None and role == "fit":
        meta = [m for m in meta if int(m["file"].split("_", 1)[0]) == info["held_out"]]
    if not meta:
        raise ValueError(role)
    results = []
    prefix_results = []
    shared_prefix = leads == 360 and diagnostic == "legal"
    for offset in range(0, len(meta), batch_size):
        batch = meta[offset:offset + batch_size]
        initial = history = short_h[offset:offset+len(batch)] if registered_a else evaluation_block(batch, 0)
        if strong_c:
            strong_c.reset(initial)
        carry = None
        mismatch = None
        if diagnostic.startswith("mismatch"):
            files = [m["file"] for m in batch]
            if len(set(files)) < 2:
                raise ValueError("A mismatch diagnostic needs distinct physical trajectories per batch")
            mismatch = torch.tensor([next((i+k)%len(files) for k in range(1,len(files))
                                          if files[(i+k)%len(files)]!=f)
                                     for i,f in enumerate(files)],device=history.device)
        issued, stages, state, truths, durations = [], [], [], [], []
        for j in range(horizon):
            start = time.monotonic()
            if isinstance(net, CLHead) and net.features.startswith("XPF"):
                base, tape = foundation_tape(native, history)
            else:
                base, tape = native(history.contiguous()), None
            s = base if sr is None else base + correction(sr, history, base)
            if baseline == "Backbone":
                q = base
            elif baseline == "SimpleRes":
                q = s
            elif strong_b is not None:
                q, _, _ = strong_b.issue(initial, history, j, None, base)
            elif strong_c is not None:
                q, _ = strong_c.issue(history, "lttta", base)
            else:
                if diagnostic.startswith("oracle") or diagnostic == "mismatch-same-lead":
                    privileged = evaluation_block(batch, j+1)
                    residual = privileged - s
                    if diagnostic == "mismatch-same-lead":
                        # Keep the oracle refresh timing and replace its label with the
                        # neighboring trajectory at the exact same forecast lead.
                        carry = oracle_state("oracle-every-frame", carry, j, residual.index_select(0,mismatch))
                    else:
                        carry = oracle_state(diagnostic, carry, j, residual)
                if diagnostic == "state-reset":
                    carry = None
                if diagnostic == "mismatch-trajectory":
                    carry = None if carry is None else carry.index_select(0,mismatch)
                h_input = history
                if diagnostic == "shuffle":
                    h_input = history[:, :, (torch.arange(20, device=history.device)*7+3)%20]
                elif diagnostic == "reverse":
                    h_input = history.flip(2)
                if isinstance(net, FrameHead):
                    update, features = net(h_input,base,s-base)
                    q,z = s + update,frames(features)
                else:
                    q, z, carry = net(h_input, base, s, tape, carry)
                state.append(z)
            torch.cuda.synchronize()
            durations.append((time.monotonic()-start) / len(batch))
            issued.append(q)
            stages.append(s)
            if task == "C":
                truth = evaluation_block(batch, j+1)
                # Score the already-issued field before exposing any truth to a model.
                diagnostics(q, truth, s)
                truths.append(truth)
                if strong_c:
                    strong_c.reveal(truth)
                history = truth
            elif task == "B":
                history = q
        if registered_a:
            truths = [short_y[offset:offset+len(batch)]]
        elif task != "C":
            truths = [evaluation_block(batch,j+1) for j in range(horizon)]
        q, y, s = map(slices, (issued, truths, stages))
        frame, window = {}, {}
        mats = []
        for j,(pj,yj,sj) in enumerate(zip(issued,truths,stages)):
            f,w = diagnostics(pj,yj,sj)
            if j:
                increment = (pj[:, :, 0] - issued[j-1][:, :, -1]) - (yj[:, :, 0] - truths[j-1][:, :, -1])
                leading = mse(increment.double()).unsqueeze(2)
            else:
                leading = torch.zeros_like(f["physical_mse"][:, :, :1])
            increment = mse((pj-yj).double().diff(dim=2))
            f["increment_mse"] = torch.cat((leading,increment),dim=2)
            w["inference_seconds"] = torch.full_like(w["physical_mse"],durations[j])
            if j:
                w["boundary_increment_mse"] = mse((pj[:,:,0]-issued[j-1][:,:,-1])-(yj[:,:,0]-truths[j-1][:,:,-1]))
            frame[j] = {k:v.cpu() for k,v in f.items()}
            window[j] = {k:v.cpu() for k,v in w.items()}
            if state:
                rep, g, label = latent_metrics(state[j],yj-sj)
                if isinstance(net, CLHead):
                    label_embedding = F.normalize(net.residual_embedding(yj-sj), dim=-1)
                    code = F.normalize(state[j], dim=-1)
                    rep["matched_label_similarity"] = (code*label_embedding).sum(-1).mean(-1)
                    negative = label_embedding.roll(1, dims=0) if len(code)>1 else label_embedding.roll(1,dims=1)
                    rep["unmatched_label_similarity"] = (code*negative).sum(-1).mean(-1)
                window[j].update({k:v.cpu() for k,v in rep.items()})
                if offset == 0 and j in ({0,8,horizon-1} if shared_prefix else {0,horizon-1}):
                    mats.append((j,g[0].cpu(),label[0].cpu()))
        segments = {}
        ranges = [(0,20)] if leads==20 else [(0,20),(0,60),(60,120),(120,180),(0,180)]
        if leads==360:
            ranges.extend(((180,240),(240,300),(300,360),(180,360),(0,360)))
        for lo,hi in ranges:
            _, w = diagnostics(q[:,:,lo:hi],y[:,:,lo:hi],s[:,:,lo:hi])
            segments[f"{lo+1}-{hi}"] = {k:v.cpu() for k,v in w.items()}
        if leads>=180:
            first_window = window[0]["physical_mse"].clamp_min(1e-24)
            segments[f"1-{leads}"]["last_to_first_mse_ratio"] = window[horizon-1]["physical_mse"]/first_window
        first = offset == 0
        fields = {k:v[0, :, -1].cpu() for k,v in {"truth":y,"prediction":q,"residual":y-q}.items()} if first else {}
        probe = (torch.stack([F.adaptive_avg_pool1d(z.mean(1).unsqueeze(1),96).squeeze(1) for z in state],1).cpu(),
                 torch.stack([F.avg_pool2d((a-b).mean(2), 8).flatten(1) for a,b in zip(truths,stages)],1).cpu()) if state else None
        prefix_hash=fingerprint(q[:,:,:min(leads,180)])
        results.append(dict(meta=batch,frame=frame,window=window,segments=segments,mats=mats,fields=fields,probe=probe,
                            forecast_prefix_sha256=prefix_hash))
        if shared_prefix:
            short_segments={k:dict(v) for k,v in segments.items() if int(k.split("-")[1]) <= 180}
            short_segments["1-180"]["last_to_first_mse_ratio"] = window[8]["physical_mse"]/window[0]["physical_mse"].clamp_min(1e-24)
            short_fields={k:v[0,:,179].cpu() for k,v in {"truth":y,"prediction":q,"residual":y-q}.items()} if first else {}
            prefix_results.append(dict(meta=batch,frame={j:frame[j] for j in range(9)},window={j:window[j] for j in range(9)},
                                       segments=short_segments,mats=[m for m in mats if m[0]<9],fields=short_fields,
                                       probe=tuple(v[:,:9] for v in probe) if probe else None,
                                       forecast_prefix_sha256=prefix_hash))
    calls=native.calls-before
    assert calls == ((len(meta)+batch_size-1)//batch_size)*horizon
    info_payload=dict(experiment=eid,checkpoint=str(checkpoint.name) if checkpoint else None,
                      config=info,role=role,task=task,leads=leads,diagnostic=diagnostic,backbone_calls=calls)
    if shared_prefix:
        short_dest=EVAL/f"{eid}-{role}-{task}-{diagnostic}.pt"
        if not short_dest.exists():
            save_atomic(dict(info_payload,leads=180,backbone_calls=calls//2,shared_issue=True,
                             results=prefix_results),short_dest)
    save_atomic(dict(info_payload,results=results),dest)
    print(eid,role,task,leads,diagnostic,len(meta),calls,flush=True)
    return dest


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--role", required=True)
    parser.add_argument("--tasks", nargs="+", default=["B"])
    parser.add_argument("--checkpoint", type=Path, nargs="*")
    parser.add_argument("--baseline", choices=BASELINES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lock", type=Path)
    parser.add_argument("--leads", type=int)
    opts=parser.parse_args()
    for ck in (opts.checkpoint or [None]):
        for task in opts.tasks:
            evaluate(ck,opts.role,task,seed=opts.seed,baseline=opts.baseline,label_lock=opts.lock,leads=opts.leads)
