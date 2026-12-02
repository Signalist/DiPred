"""Matched single-trajectory comparison with the archived Simple-2000 residual network."""
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from flow import CHECKPOINT, RAW, SOURCE, Native, sha
from reliability.backbone import configure
from research.corrector_baseline_recovery.fit import sampling
from research.corrector_simple_baseline.data import Data
from research.corrector_simple_baseline.fit import STEPS, optimization
from research.corrector_simple_baseline.measure import weighted
from research.corrector_simple_baseline.model import fields, network, physical_residual
from research.corrector_window_study.data import tensor_sha
from .data import CACHE, ROOT, Episodes
from .full_residual_train import atomic_save
from .metrics import record


ARCHIVE = SOURCE / "results/corrector_simple_baseline"
RESULTS = ROOT / "results"
TAG = "simple_res_comparison"
WEIGHT = ROOT / "weights" / f"{TAG}_difference_42.pt"
DIFFERENCE_WEIGHT = .5


def read(path):
    return json.loads(path.read_text())


def load_original(selection, device):
    path = ARCHIVE / selection["checkpoint"]
    if sha(path) != selection["sha256"]:
        raise ValueError(f"Simple checkpoint checksum mismatch at {path}")
    net = network(device)
    net.load_state_dict(torch.load(path, map_location=device))
    return net


def fit_candidate(native):
    config = read(ARCHIVE / "config.json")
    frozen = read(ARCHIVE / "FROZEN.json")
    for filename, digest in frozen["sources_sha256"].items():
        if sha(ARCHIVE / filename) != digest:
            raise ValueError(f"Original training record changed at {filename}")
    assert sha(CHECKPOINT) == read(ARCHIVE / "sources.json")["backbone"]["packaged_checkpoint_sha256"]
    norm = {"mean": native.mean, "std": native.std}
    assert {k: v.flatten().tolist() for k, v in norm.items()} == config["normalization"]
    log_dir = CACHE / TAG
    log_dir.mkdir(parents=True, exist_ok=True)
    data = Data(RAW, SOURCE / ".cache/corrector_simple_baseline", log_dir)
    train, dev = (data.split(k) for k in ("train", "development"))
    assert len(train.cases) == 822 and len(dev.cases) == 24
    inputs, probes = (fields(split, norm) for split in (train, dev))
    for k in ("train", "development"):
        archived = read(ARCHIVE / f"native_{k}.json")
        actual = read(log_dir / f"native_{k}.json")
        assert actual["P_sha256"] == archived["P_sha256"] and actual["identity"] == archived["identity"]
    scale = config["physical_residual_rms"]
    physical = (train.y.double() - train.p.double()).square().mean((1,2,3,4))
    assert abs(float(weighted(physical, train.cases).sqrt()) - scale) < 1e-12
    labels = (train.y - train.p) / scale
    plan = sampling(train, 42, False)
    selections = frozen["checkpoints"]
    plan_hash = tensor_sha(plan)
    assert plan_hash == selections["selected"]["schedule_sha256"]
    plan = plan.cuda()
    source = load_original(selections["selected"], "cuda").eval()

    def dev_mse(model):
        residual = physical_residual(model, probes, scale)
        mse = (residual.double() - (dev.y.double() - dev.p.double())).square().mean((1,2,3,4))
        return float(weighted(mse, dev.cases))

    replay = dev_mse(source)
    assert abs(replay - selections["selected"]["development_mse"]) < 1e-12
    model = load_original(selections["native"], "cuda")
    count = sum(p.numel() for p in model.parameters())
    assert count == config["parameters"] == 3042
    optimizer, scheduler = optimization(model, config["updates"])
    best_score, best_weights = float("inf"), None
    curve = []
    start = perf_counter()
    for step in range(config["updates"] + 1):
        if step in STEPS:
            mse = dev_mse(model)
            curve.append(dict(step=step, development_mse=mse))
            if mse < best_score:
                best_score, best_step = mse, step
                best_weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if step == config["updates"]:
            break
        model.train()
        i = plan[step]
        optimizer.zero_grad(set_to_none=True)
        error = model(inputs[0][i], inputs[1][i]) - labels[i]
        loss = error.square().mean() + DIFFERENCE_WEIGHT * error.diff(dim=2).square().mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
    pd.DataFrame(curve).to_csv(RESULTS / f"{TAG}_curve.csv", index=False)
    provenance = dict(config_sha256=sha(ARCHIVE/"config.json"), backbone_sha256=sha(CHECKPOINT),
                      initial_sha256=selections["native"]["sha256"], simple_sha256=selections["selected"]["sha256"],
                      schedule_sha256=plan_hash, implementation_sha256=sha(Path(__file__)),
                      simple_dev_replay=replay, simple_step=selections["selected"]["step"],
                      proposed_step=best_step, proposed_dev=best_score, updates=config["updates"],
                      batch=config["batch"], parameters=count, seed=config["seed"], scale=scale,
                      difference_loss_weight=DIFFERENCE_WEIGHT, train_seconds=perf_counter()-start)
    atomic_save(dict(model=best_weights, provenance=provenance), WEIGHT)
    model.load_state_dict(best_weights)
    return source, model.eval(), provenance


@torch.inference_mode()
def score(native, source, candidate, meta):
    ds = Episodes("dipred", "dev")
    cases = ds.cases(400, "dev")
    assert len(cases) == 24 and len({r["file"] for r in cases}) == 12
    rows, costs = [], []
    labels = []
    def count_calls(_, args):
        t = int(args[1].item())
        if t == 99 and torch.count_nonzero(args[0]).item():
            raise ValueError("Expected a zero initial diffusion state")
        labels.append(t)
    hook = native.net.net.register_forward_pre_hook(count_calls)
    try:
        for arm, net in (("no_corrector", None), ("simple", source), ("proposed_difference", candidate)):
            times = []
            memory = []
            for case in cases:
                seq = ds.load([case], 400)
                history = seq[:, :, :20].contiguous()
                for t in range(0,400,20):
                    labels.clear()
                    torch.cuda.reset_peak_memory_stats()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    point = native(history)
                    assert labels == [99,66,33,0]
                    start.record()
                    if net is None:
                        prediction = point
                    else:
                        x = (history - native.mean) / native.std
                        p = (point - native.mean) / native.std
                        prediction = point + meta["scale"] * net(x, p)
                    end.record()
                    end.synchronize()
                    times.append(start.elapsed_time(end))
                    memory.append(torch.cuda.max_memory_allocated())
                    assert prediction.isfinite().all()
                    record(rows, "dipred", 42, "dev", arm, [case], t,
                           prediction, seq[:, :, 20+t:40+t])
                    history = prediction.contiguous()
            costs.append(dict(arm=arm, windows=len(times), denoiser_calls=4*len(times),
                              head_parameters=0 if net is None else meta["parameters"],
                              head_gpu_ms_median=float(np.median(times)), process_peak_bytes=max(memory)))
    finally:
        hook.remove()
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / f"{TAG}_windows.csv.gz", index=False)
    pd.DataFrame(costs).to_csv(RESULTS / f"{TAG}_cost.csv", index=False)
    return df


def summarize(df):
    key = ["condition", "file", "origin", "t"]
    baseline = df[df.arm=="simple"][key+["mse","dc"]].rename(columns={"mse":"simple_mse","dc":"simple_dc"})
    rows = []
    for arm, data in df.groupby("arm"):
        paired = data.merge(baseline, on=key, validate="one_to_one")
        assert len(paired) == len(baseline) == len(data)
        for lo, hi in ((1,20),(21,40),(21,200),(161,200),(201,400),(1,400)):
            part = paired[(paired.t>=lo-1)&(paired.t<hi)]
            files = part.groupby(["condition","file"])[["mse","dc","simple_mse","simple_dc"]].mean()
            by_re = files.groupby("condition").mean()
            for re, row in [*by_re.iterrows(), ("equal_Re", by_re.mean())]:
                subset = files if re == "equal_Re" else files.xs(re)
                gain = row.simple_mse - row.mse
                mean_gain = row.simple_dc - row.dc
                rows.append(dict(arm=arm,lo=lo,hi=hi,condition=re,files=len(subset),
                                 better=int((subset.mse<subset.simple_mse).sum()),mse=row.mse,
                                 simple_mse=row.simple_mse,gain_pct=100*gain/row.simple_mse,
                                 mean_pct=100*mean_gain/row.simple_mse,wave_pct=100*(gain-mean_gain)/row.simple_mse))
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"{TAG}_summary.csv", index=False)
    print(out.query('lo==21 and hi==200 and condition=="equal_Re"').to_string(index=False))


if __name__=="__main__":
    configure()
    native = Native()
    simple, proposed, provenance = fit_candidate(native)
    summarize(score(native, simple, proposed, provenance))
    (RESULTS / f"{TAG}_protocol.json").write_text(json.dumps(provenance, indent=2)+"\n")
