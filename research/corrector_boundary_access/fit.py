"""Train fixed-budget direct residual heads with restartable optimizer states."""

from time import perf_counter

import torch

from research.corrector.run import sha
from research.corrector_residual_feedback.data import write_tensor
from research.corrector_residual_feedback.fit import seed, state_digest
from research.corrector_spacetime_optimization.fit import config_hash, random_state, restore
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json, tensor_sha

from research.corrector_cross_window_spacetime.archive import verify_prefix
from .loss import loss_values, flow_offsets
from .protocol import CHECKPOINTS

PREFIX, UPDATES = 1000, 6000
from .model import network
from .protocol import CACHE, OUT, ROOT


class Trainer:
    def __init__(self, scope, data, inputs, history, scale, schedule, initial):
        self.scope, self.data, self.inputs, self.scale = scope, data, inputs, scale
        self.device = inputs.device
        self.target = (data.y-data.p)/scale
        self.history = (history/scale).float().detach()
        self.flow = flow_offsets(data.p,data.x,scale)
        self.initial = initial
        self.schedule = schedule.to(self.device)
        self.identity = dict(input=tensor_sha(inputs), target=tensor_sha(self.target), history=tensor_sha(self.history),
                             schedule=tensor_sha(schedule), initialization=state_digest(initial),
                             native=tensor_sha(data.p), observed=tensor_sha(data.x), flow=tensor_sha(self.flow))
        for parent in ("fits", "checkpoints", "training_states"):
            (OUT / parent).mkdir(exist_ok=True)

    def fit(self, name, specification, weights, prefix=None, terminal=UPDATES, replay=None):
        assert bool(weights) == (prefix is not None)
        label = f"{self.scope}_{name}"
        config = dict(name=label, scope=self.scope, specification=specification, weights=weights,
                      first=PREFIX if prefix else 0, terminal=terminal, scale=self.scale,
                      updates=UPDATES, seed=42, width=32, clip=1., lr=.001, lr_end=1e-6, weight_decay=1e-5,
                      batch=8, layout="NCDHW", shared=prefix, **self.identity)
        digest = config_hash(config)
        receipt = OUT / "fits" / f"{label}.json"
        if receipt.is_file():
            record = read_json(receipt)
            assert record["config"] == config and record["config_hash"] == digest
            assert all(sha(ROOT / r["path"]) == r["sha256"] for r in record["training"] + record["states"])
            return record
        seed()
        net = network(self.initial, self.device)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
        decay = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=UPDATES-1, eta_min=1e-6)
        old_rows = prefix["training"] if prefix else []
        step, elapsed, rows, snapshots, stats = 0, 0., list(old_rows), [], []
        journal = CACHE / f"{label}.pt"
        started = perf_counter()
        if journal.is_file():
            info = torch.load(journal, map_location="cpu", weights_only=False)
            assert info["config_hash"] == digest
            restore(net, opt, decay, info)
            step, elapsed, rows, snapshots = [info[k] for k in ("step", "elapsed", "rows", "snapshots")]
            stats = [t.to(self.device) for t in info["stats"]]
            print("RESUMED", label, step, flush=True)
        elif prefix:
            path = ROOT / prefix["path"]
            assert sha(path) == prefix["sha256"]
            info = torch.load(path, map_location="cpu", weights_only=False)
            assert info["step"] == PREFIX == info["scheduler"]["last_epoch"]
            restore(net, opt, decay, info)
            step = PREFIX
        else:
            assert not any(torch.count_nonzero(t) for t in net[-1].parameters())

        terms = ("total", "mse", *weights, "gradient_norm", "gradient_after_clip", "clip_frequency")
        for i in range(step, terminal+1):
            at_checkpoint = i in CHECKPOINTS and (not rows or rows[-1]["step"] != i)
            if at_checkpoint:
                weight_path = OUT / "checkpoints" / f"{label}_{i}.pt"
                cpu = {key: value.detach().cpu() for key, value in net.state_dict().items()}
                if weight_path.is_file():
                    assert state_digest(torch.load(weight_path, map_location="cpu", weights_only=True)) == state_digest(cpu)
                else:
                    write_tensor(weight_path, cpu)
                if replay is not None and i <= PREFIX:
                    old = replay["training"][list(CHECKPOINTS).index(i)]
                    original = torch.load(ROOT / old["path"], map_location="cpu", weights_only=True)
                    err = max(float((value-original[key]).abs().max()) for key, value in cpu.items())
                    assert err <= 1e-7, (label, i, err)
                summary = [None]*len(terms)
                if stats:
                    block = torch.stack(stats)
                    assert torch.isfinite(block).all()
                    summary = block.mean(0).tolist()
                row = dict(step=i, path=str(weight_path.relative_to(ROOT)), sha256=sha(weight_path),
                           lr=opt.param_groups[0]["lr"], **dict(zip(terms, summary)))
                rows.append(row)
                stats.clear()
                print("STEP", label, i, row["mse"], row["gradient_norm"], flush=True)
                path = OUT / "training_states" / f"{label}_{i}.pt"
                state = self.state(net, opt, decay, digest, i)
                if not path.is_file():
                    write_tensor(path, state)
                snapshots.append(dict(step=i, path=str(path.relative_to(ROOT)), sha256=sha(path)))
            if i % 100 == 0 or i == terminal:
                checkpoint = self.state(net, opt, decay, digest, i)
                write_tensor(journal, dict(checkpoint, rows=rows, snapshots=snapshots,
                                          stats=torch.stack(stats).cpu() if stats else [],
                                          elapsed=elapsed+perf_counter()-started))
            if i == terminal:
                break
            ix = self.schedule[i]
            net.train()
            opt.zero_grad(set_to_none=True)
            guess = net(self.inputs[ix])
            parts = loss_values(guess, self.target[ix], self.history[ix], weights, self.flow[ix])
            total = parts["mse"] + sum(parts[t]*w for t, w in weights.items())
            total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
            measured = torch.stack((total, parts["mse"], *(parts[t] for t in weights), gradient,
                                    gradient.clamp_max(1), (gradient > 1).float())).detach()
            stats.append(measured)
            opt.step()
            decay.step()
        assert rows[-1]["step"] == terminal and snapshots[-1]["step"] == terminal
        record = dict(training=rows, states=snapshots, config=config, config_hash=digest, reused=False,
                      elapsed_seconds=elapsed+perf_counter()-started)
        atomic_json(receipt, record)
        journal.unlink(missing_ok=True)
        print("FINISHED", label, terminal, record["elapsed_seconds"], flush=True)
        return record

    def state(self, net, opt, decay, digest, step):
        return dict(config_hash=digest, step=step, model=net.state_dict(), optimizer=opt.state_dict(),
                    scheduler=decay.state_dict(), rng=random_state(), schedule_sha256=self.identity["schedule"])


def signed_prefix(record, rows=None):
    state = next(r for r in record["states"] if r["step"] == PREFIX)
    training = rows if rows is not None else record["training"]
    checkpoint = next(r for r in training if r["step"] == PREFIX)
    prefix = verify_prefix(ROOT / state["path"], PREFIX, checkpoint, record["config"]["schedule"], record["config_hash"])
    return dict(prefix, training=[r for r in training if r["step"] <= PREFIX])
