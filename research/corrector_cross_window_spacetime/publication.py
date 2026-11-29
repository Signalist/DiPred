"""Exercise the release protocol and measure real, interleaved GPU costs."""

from statistics import median
from time import perf_counter

import numpy as np
import torch

from research.corrector_anchored_history.publication import load_publisher
from research.corrector_history_free_refinement.deploy import Publisher
from research.corrector_incremental_structure.teachers import full_teacher
from research.corrector_residual_feedback.data import LABELS
from research.corrector_residual_feedback.model import base
from research.corrector_transfer_diagnosis.development import keyed_table
from research.corrector_window_study.data import read_json, tensor_sha
from research.corrector_spacetime_optimization.fit import config_hash

from .deploy import Cache, DirectPublisher, load_cache, save_cache
from .evaluate import checkpoint, forecast
from .model import design, historical_residual
from .protocol import CACHE, OUT, VALIDATION
from .weights import load_archived


def case_index(view):
    case = read_json(VALIDATION / "experiment_plan.json")["fixed_case"]
    index = next(i for i, r in enumerate(view.data.cases) if (r["file"], r["start"]) == (case["file"], case["start"]))
    return case, slice(index, index+1)


@torch.inference_mode()
def benchmark(study, view, methods, frozen, repeats=25, warmup=5):
    assert repeats > 0 and warmup >= 0
    case, ix = case_index(view)
    data = view.data
    observed, earlier, previous_native, previous_reference = data.x[ix], data.previous_x[ix], data.previous_p[ix], view.historical[ix]
    network = study.triplets.source.backbone
    teacher, _ = full_teacher(study, observed.device)
    native = Publisher(network, teacher, study.norm, study.cfg["external_rms"], view.scale)
    plans = {}
    issue = case["start"] + 20

    def add(arm, mode, fn, heads=(), cache=0, trainable=0):
        models = (network, *heads)
        assert all(not p.requires_grad for m in models for p in m.parameters())
        plans[arm, mode] = fn, sum(p.numel() for m in models for p in m.parameters()), cache, trainable

    add("Native", "hot", lambda: native.native(observed))
    add("S3", "hot", lambda: native(observed), (teacher,))
    for name in ("B", "AE0_EN"):
        publisher = load_publisher(name, native=native)
        modules = (teacher, publisher.i0, *(m for m in (publisher.head,) if m is not None))
        if name == "B":
            add(name, "hot", lambda m=publisher: m.issue(observed, issue).forecast, modules)
        else:
            cached = publisher.issue(earlier, issue-20).baseline
            add(name, "hot", lambda m=publisher, c=cached: m.issue(observed, issue, previous=c).forecast, modules,
                sum(v.numel()*v.element_size() for v in cached if torch.is_tensor(v)))
            add(name, "recompute", lambda m=publisher: m.issue(observed, issue, earlier=earlier).forecast, modules)
    chosen = frozen["selections"]["extended"]["arm"]
    cases = {key: (nam, checkpoint(methods[nam], 6000))
             for key, nam in (("CR-R", "CR-R-F0000"), ("CR-RP", "CR-RP-F0000"), ("primary", chosen))}
    for label, (name, row) in cases.items():
        branch = methods[name]["specification"]["branch"]
        net = load_archived(row, observed.device).requires_grad_(False)
        trainable = sum(p.numel() for p in net.parameters())
        has_history, needs_s3 = branch != "CR0", branch == "CR-RP"

        version = config_hash(dict(backbone=study.triplets.source.identity, checkpoint=row["sha256"],
                                   history_reference=view.identity["s3_sha256"] if needs_s3 else None))
        system = DirectPublisher(native, net, branch, view.scale, version)
        file = case["file"]
        cached = Cache(version, file, issue-20, (issue-20, issue), previous_native,
                       previous_reference if needs_s3 else None) if has_history else None
        if cached is not None:
            cache_file = CACHE / f"publication_{label}.pt"
            save_cache(cache_file, cached)
            verified = load_cache(cache_file, observed.device)
            assert torch.equal(verified.native, cached.native)
            if needs_s3:
                assert torch.equal(verified.historical_reference, cached.historical_reference)
        hot = lambda s=system, c=cached: s.issue(observed, file, issue, previous=c).forecast
        slot_bytes = previous_native.numel()*previous_native.element_size()
        active = (net, teacher) if needs_s3 else (net,)
        cache_bytes = slot_bytes*int(has_history)
        if needs_s3:
            cache_bytes += previous_reference.numel()*previous_reference.element_size()
        offline_history = historical_residual(observed, previous_native)
        offline_inputs = design(observed, data.p[ix], study.norm, view.scale, branch, offline_history, previous_reference)
        offline = data.p[ix].double()+forecast(row, offline_inputs, view.scale).double()
        torch.testing.assert_close(hot(), offline, rtol=0, atol=1e-6)
        add(label, "hot", hot, active, cache_bytes, trainable)
        if has_history:
            cold = lambda s=system: s.issue(observed, file, issue, earlier=earlier).forecast
            add(label, "recompute", cold, active, trainable=trainable)
            torch.testing.assert_close(hot(), cold(), rtol=0, atol=1e-6)
        if needs_s3:
            add(label, "hot_prepare_next", lambda s=system, c=cached: s.issue(
                observed, file, issue, previous=c, cache_reference=True).forecast, active, cache_bytes, trainable)

    traces, raw, summaries = [], [], []
    for (model, mode), (fn, _, _, _) in plans.items():
        labels = []

        def inspect(_, args):
            assert args[0].shape[0] == 1
            if len(labels) % 4 == 0:
                assert not torch.count_nonzero(args[0])
            labels.append(int(args[1].item()))

        hook = network.net.register_forward_pre_hook(inspect)
        try:
            prediction = fn()
        finally:
            hook.remove()
        assert labels == LABELS*(2 if mode == "recompute" else 1)
        traces.append(dict(model=model, mode=mode, labels=labels, output=tensor_sha(prediction)))
    device = observed.device
    keys = list(plans)
    rng = np.random.default_rng(42)
    for round_id in range(-warmup, repeats):
        for offset, position in enumerate(rng.permutation(len(keys))):
            name, phase = keys[position]
            torch.cuda.synchronize(device)
            initial = torch.cuda.memory_allocated(device)
            torch.cuda.reset_peak_memory_stats(device)
            begin = perf_counter()
            plans[name, phase][0]()
            torch.cuda.synchronize(device)
            ms = 1000*(perf_counter()-begin)
            peak = torch.cuda.max_memory_allocated(device)
            if round_id >= 0:
                raw.append(dict(model=name, phase=phase, round=round_id, order=offset, ms=ms, peak_bytes=peak,
                                incremental_peak_bytes=peak-initial))
    paired = {r["round"]: r["ms"] for r in raw if (r["model"], r["phase"]) == ("Native", "hot")}
    for name, phase in keys:
        _, params, cached, trained = plans[name, phase]
        rows = [r for r in raw if (r["model"], r["phase"]) == (name, phase)]
        summaries.append(dict(model=name, phase=phase, parameters=params, trainable_parameters=trained, cache_bytes=cached,
                              median_ms=median(r["ms"] for r in rows), paired_delta_native_ms=median(r["ms"]-paired[r["round"]] for r in rows),
                              peak_bytes=max(r["peak_bytes"] for r in rows), incremental_peak_bytes=max(r["incremental_peak_bytes"] for r in rows),
                              repeats=len(rows), hardware=torch.cuda.get_device_name(device), precision="FP32", batch=1))
    keyed_table(OUT / "inference_cost.csv", summaries)
    keyed_table(OUT / "inference_rounds.csv", raw)
    return dict(case=case, traces=traces, repeats=repeats, warmup=warmup)


@torch.inference_mode()
def fixed_fields(study, view, methods, frozen):
    case, ix = case_index(view)
    observed, native, target = (getattr(view.data, key)[ix] for key in ("x", "p", "y"))
    h = historical_residual(observed, view.data.previous_p[ix])
    ref = view.historical[ix]
    winner = frozen["selections"]["extended"]["arm"]
    fields = {"past19": h[0, :, -2], "past20": h[0, :, -1], "truth1": (target-native)[0, :, 0],
              "truth2": (target-native)[0, :, 1], "physical_true_boundary": (target[:, :, 0]-observed[:, :, -1])[0]}
    for arm in {winner, "CR-R-F1111", "CR-R-J4-cross-add", "CR-RP-F1111", "CR-RP-J4-cross-add"}:
        branch = methods[arm]["specification"]["branch"]
        slots = design(observed, native, study.norm, view.scale, branch, h, ref)
        r = forecast(checkpoint(methods[arm], 6000), slots, view.scale)
        fields[arm+"-lead1"] = r[0, :, 0]
        fields[arm+"-lead2"] = r[0, :, 1]
    rows = [dict(field=label, channel=channel, iy=y, ix=x, value=v)
            for label, field in fields.items() for channel, plane in zip(("u", "v"), field.tolist())
            for y, line in enumerate(plane) for x, v in enumerate(line)]
    keyed_table(OUT / "fixed_fields.csv", rows)
