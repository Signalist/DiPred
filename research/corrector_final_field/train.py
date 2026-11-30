"""Continue the signed endpoint MSE optimizer without changing its inputs."""
from time import perf_counter

import torch

from research.corrector.run import sha
from research.corrector_boundary_access.fit import signed_prefix
from research.corrector_boundary_access.model import design, historical_residual, network
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_residual_feedback.run import references
from research.corrector_spacetime_optimization.fit import config_hash, random_state, restore
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json, tensor_sha

from .loss import terms
from .protocol import CACHE, OUT, PRIOR, ROOT, STEPS, WEIGHTS, certify


def train(study):
    if (OUT / "FROZEN.json").exists():
        raise RuntimeError("Training is sealed for this study")
    _, audit = certify(PRIOR)
    assert sha(PRIOR / "fits_main.json") == audit["files"]["fits_main.json"]
    parent = read_json(PRIOR / "fits_main.json")["models"]["R-endpoint_MSE"]
    prefix = signed_prefix(parent)
    assert audit["checkpoints"][prefix["path"]] == prefix["sha256"]
    data = study.get("train")[0]
    scale = study.scale
    history = historical_residual(data.x, data.previous_p)
    inputs = design(data.x, data.p, study.norm, scale, "R-endpoint", history)
    target = (data.y - data.p) / scale
    schedule = study.schedule
    identity = dict(input=tensor_sha(inputs), target=tensor_sha(target), schedule=tensor_sha(schedule))
    assert len(data.cases) == 822
    assert all(parent["config"][k] == v for k, v in identity.items())
    physical = data.p / scale, data.y / scale, data.x[:, :, -2:] / scale
    initial = references()[2]
    for subdir in ("fits", "checkpoints", "training_states"):
        (OUT / subdir).mkdir(exist_ok=True)
    return {name: fit(name, weights, inputs, target, physical, schedule, initial, prefix, identity)
            for name, weights in WEIGHTS.items()}


def fit(name, weights, inputs, target, physical, schedule, initial, prefix, identity):
    config = dict(name=name, weights=weights, shared=prefix, **identity)
    signature = config_hash(config)
    receipt = OUT / "fits" / f"{name}.json"
    journal = CACHE / f"{name}.pt"
    if receipt.exists():
        result = read_json(receipt)
        assert result["config_hash"] == signature
        assert all(sha(ROOT / r["path"]) == r["sha256"] for r in result["training"] + result["states"])
        return result
    model = network(initial, inputs.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5999, eta_min=1e-6)
    source = journal if journal.exists() else ROOT / prefix["path"]
    state = torch.load(source, map_location="cpu", weights_only=False)
    assert state["schedule_sha256"] == identity["schedule"]
    if source == journal:
        assert state["config_hash"] == signature
    else:
        assert state["step"] == 1000
    restore(model, optimizer, scheduler, state)
    prior_elapsed = state.get("elapsed", 0.)
    rows = state.get("rows", list(prefix["training"]))
    snapshots = state.get("states", [])
    batch_stats = [v.to(inputs.device) for v in state.get("stats", ())]
    started = perf_counter()
    schedule = schedule.to(inputs.device)
    columns = ("mse", *weights, "gradient_norm", "clip_frequency")
    for step in range(state["step"], 6001):
        if step in STEPS and step > rows[-1]["step"]:
            average = torch.stack(batch_stats).mean(0).cpu()
            assert torch.isfinite(average).all()
            batch_stats.clear()
            path = OUT / "checkpoints" / f"{name}_{step}.pt"
            write_tensor(path, {k:v.detach().cpu() for k,v in model.state_dict().items()})
            rows.append(dict(step=step,path=str(path.relative_to(ROOT)),sha256=sha(path),
                             lr=optimizer.param_groups[0]["lr"], **dict(zip(columns,average.tolist()))))
            print("STEP", name, step, rows[-1]["mse"], flush=True)
        if step % 100 == 0:
            snapshot = dict(step=step, model=model.state_dict(), optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(), rng=random_state(),
                            schedule_sha256=identity["schedule"], config_hash=signature)
            if step in STEPS and (not snapshots or step > snapshots[-1]["step"]):
                path = OUT / "training_states" / f"{name}_{step}.pt"
                write_tensor(path, snapshot)
                snapshots.append(dict(step=step,path=str(path.relative_to(ROOT)),sha256=sha(path)))
            write_tensor(journal, dict(snapshot, rows=rows, states=snapshots,
                                       stats=torch.stack(batch_stats).cpu() if batch_stats else [],
                                       elapsed=prior_elapsed+perf_counter()-started))
        if step == 6000:
            break
        ix = schedule[step]
        optimizer.zero_grad(set_to_none=True)
        parts = terms(model(inputs[ix]), target[ix], *(value[ix] for value in physical))
        (parts["mse"] + sum(parts[k]*v for k,v in weights.items())).backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        batch_stats.append(torch.stack((*(parts[k] for k in ("mse",*weights)),
                                        gradient, (gradient > 1).float())).detach())
        optimizer.step()
        scheduler.step()
    result = dict(config=config, config_hash=signature, training=rows,
                  states=snapshots, elapsed_seconds=prior_elapsed+perf_counter()-started)
    atomic_json(receipt,result)
    journal.unlink(missing_ok=True)
    print("FINISHED", name, result["elapsed_seconds"], flush=True)
    return result
