"""Train matched state-update heads behind the same frozen issued forecast."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from data_band import MatchedWindows
from dictionary_head import energy
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_dictionary import BASIS, COVERAGE, EXPERTS, OUTPUT, ROOT, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive
from recurrent_rotation import MODES, RecurrentRotation, causal_summary, rollout
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from train_prefix import configure

SHELF = ROOT / "recurrent_rotation"


def verify_update():
    proposal = torch.arange(20, dtype=torch.float64).reshape(1, 1, 20, 1, 1)/20
    gate = proposal.flip(2)*.8+.1
    seed = torch.full_like(proposal[:, :, 0], .5)
    results = {
        mode: causal_summary(proposal, gate, seed, mode) for mode in MODES
    }
    previous = seed
    checks = []
    for h, a in zip(proposal.unbind(2), gate.unbind(2)):
        previous = (1-a)*h+a*previous
        checks.append(previous)
    torch.testing.assert_close(results["recurrent_one"], torch.stack(checks, dim=2), rtol=1e-12, atol=1e-12)
    for mode, actual in results.items():
        changed = causal_summary(torch.cat((proposal[:, :, :4], 2*proposal[:, :, 4:]), dim=2), gate, seed, mode)
        assert torch.equal(changed[:, :, :4], actual[:, :, :4])
        assert not torch.equal(changed[:, :, 4:], actual[:, :, 4:])


def restore(path, step):
    file = path / f"step{step}.pt"
    assert read_json(path / "receipt.json")["products"][file.name] == sha_file(file)
    net = RecurrentRotation().cuda().eval()
    net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return net


def train(path, items, y, program, held, mode, seed, digest):
    if path and (path / "receipt.json").exists():
        assert verify(path)["definition"] == digest
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    net = RecurrentRotation().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=.00065, weight_decay=.001)
    traces, dev = [], []
    start = perf_counter()
    for step, ids in enumerate(program, 1):
        i = torch.as_tensor(ids, device=y.device)
        prediction, action, state, gate = net(items, i, mode)
        loss = monitored_loss(prediction, y[i])
        opt.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), .8)
        grads = [part.weight.grad.norm() for part in (net.readout, net.state, net.initialize, net.query[0])]
        initial = items.action[i]
        if step == 1:
            assert torch.equal(action, initial) and grads[0] > 0
        if step == 2:
            assert min(grads) > 0, (mode, [float(g) for g in grads])
        opt.step()
        terms = (*loss, action.square().mean(), (action-initial).square().mean(), state.var(),
                 gate.mean(), gate.var(), norm, *grads, (energy(action)-energy(initial)).abs().amax())
        traces.append([step, perf_counter()-start, *torch.stack(terms).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(net.state_dict(), path / f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, packet, _ in held:
                error = (rollout(net, packet, mode)-panel.data["y"]).square().mean((1, 3, 4)).cpu()
                by_file = pd.DataFrame(error.numpy()).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                dev.append([step, panel.scope, by_file.mean(), by_file.iloc[0], by_file.iloc[:5].mean(),
                            by_file.iloc[-5:].mean()])
    frame = pd.DataFrame(traces, columns=("step", "seconds", "mse", "first", "early5", "late5",
                                         "action_energy", "rotation_energy", "state_variance", "gate_mean",
                                         "gate_variance", "gradient", "readout_grad", "state_grad",
                                         "initialize_grad", "query_grad", "max_patch_energy_drift"))
    assert np.isfinite(frame).all().all() and frame.max_patch_energy_drift.max() < 2e-7
    if path:
        frame.to_csv(path / "train.csv", index=False)
        pd.DataFrame(dev, columns=("step", "scope", "mse", "first", "early5", "late5")).to_csv(
            path / "validation.csv", index=False)
        save_receipt(path, "receipt.json", definition=digest, updates=len(program), seed=seed, mode=mode,
                     distinct_windows=len(items), examples=sum(map(len, program)),
                     parameters=sum(p.numel() for p in net.parameters()), new_native_denoises=0,
                     new_confirmation_opened=0)
    else:
        print(f"{mode}: exact initialization and live query, state and initial-state gradients", flush=True)


def run(seed, smoke):
    verify_update()
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    out = SHELF / str(seed)
    file = out / "definition.json"
    code = ("RECURRENCE.md", "recurrent_rotation.py", Path(__file__).name)
    definition = dict(source=bank.provenance, seed=seed, steps=list(STEPS), arms=list(MODES),
                      base=sha_file(OUTPUT / "42" / "definition.json"),
                      code={name: sha_file(ROOT / name) for name in code})
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        if file.exists():
            assert read_json(file) == definition
        else:
            write(file, definition)
    raw, fits = [], {}
    for fold in range(len(FOLDS)):
        inputs, y, program, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        if smoke:
            for arm in MODES:
                train(None, inputs, y, program[:4], [], arm, seed, None)
            return
        for arm in MODES:
            loc = out / str(fold) / arm
            train(loc, inputs, y, program, held, arm, seed, sha_file(file))
            fits[f"{fold}/{arm}"] = sha_file(loc / "receipt.json")
            for step in STEPS:
                model = restore(loc, step)
                for panel, packet, _ in held:
                    result = rollout(model, packet, arm).cpu()
                    records(raw, panel, fold, arm, step, seed, result)
            print(f"seed {seed} fold {fold} {arm} complete", flush=True)
    data = with_columns(pd.DataFrame(raw))
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(out, "receipt.json", definition=sha_file(file), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", choices=(42, 7, 109), type=int, default=42)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed, args.smoke)
