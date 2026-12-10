"""Train the observed-prefix predictor and equal-capacity outer heads."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from build_issue import HERE as PREVIOUS, load
from fit_cylinder_state import schedule, verify_clock
from fit_material import set_device
from hindcast_model import query, support
from issue_hindcast import pinned_head
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_hindcast import OUT as ANCHORS, STEPS
from run_innovations import KEYS, read_json, write
from sequence_model import UNIT, low
from train_span import OUT as SPAN, SpanHead
from prefix_model import ARMS, AdaptHead, PrefixVelocity, apply_update, context, target_suffix, updates

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs"
INNER_STEPS = 600
CHECKS = (120, 240, 480, INNER_STEPS)
COMPRESS = {"method": "gzip", "mtime": 0}


def configure():
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32 = True


def anchor_model(seed):
    return pinned_head(SPAN / str(seed) / "observed", SpanHead)


def anchor_fields(x, a, h, b, rates, past, blends, model):
    current = query(x, a, h, b, rates)
    tokens = support(x, past, rates)[0]["observed"]
    weight = a.new_tensor(blends)[rates.long() - 1, None, :, None, None]
    direction = h - a
    blend = a + weight * direction
    point, _ = model(current, tokens, blend, direction, "observed")
    return current, tokens, direction, blend, point


@torch.no_grad()
def prefix_evidence(model, x, rates, idx, checkpoint):
    out = []
    for ids in np.array_split(np.arange(len(x)), np.arange(8, len(x), 8)):
        past = x[ids]
        rate = rates[ids]
        pred, phi = model.issue(past, rate)
        truth = target_suffix(past)
        e = (truth - pred) / UNIT
        full = updates(phi, e)
        before = past[:, :, :16].contiguous()
        pre_point, pre_phi = model.issue(before, rate, cuts=(8, 12))
        assert torch.equal(pre_point, pred[:, :8]) and torch.equal(pre_phi, phi[:, :8])
        prior = updates(pre_phi, (target_suffix(before, (8, 12)) - pre_point) / UNIT)
        for split, labels, issued, features, ws in (
            ("adapted", truth, pred, phi, full),
            ("withheld_suffix", truth[:, 8:], pred[:, 8:], phi[:, 8:], prior),
        ):
            for arm, v in ws.items():
                update = apply_update(features, v) * UNIT
                values = (issued + update - labels).square().mean((2, 3, 4)).cpu().numpy()
                energy = update.square().mean((2, 3, 4)).cpu().numpy()
                for j in range(values.shape[1]):
                    out.append(idx.iloc[ids][list(KEYS)].assign(
                        split=split, arm=arm, checkpoint=checkpoint,
                        cut=(8 if split == "adapted" else 16) + (j // 4) * 4,
                        lead=j % 4 + 1, low_mse=values[:, j], update_energy=energy[:, j]))
    return pd.concat(out, ignore_index=True)


def fit_prefix(seed, root, ids, fit, held):
    file = root / "prefix.pt"
    receipt = root / "prefix.json"
    model = PrefixVelocity().cuda()
    if receipt.exists():
        known = read_json(receipt)
        assert all(digest(root / k) == v for k, v in known["products"].items())
        model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        return model.eval()
    torch.manual_seed(seed)
    model = PrefixVelocity().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0005)
    fx, fr, _ = fit
    log, val = [], []
    rng = np.random.default_rng(seed + 1000)
    cuts = np.repeat((4, 8, 12, 16), INNER_STEPS // 4)
    rng.shuffle(cuts)
    start = perf_counter()
    for step, (batch, cut) in enumerate(zip(ids, cuts), 1):
        x, rates = fx[batch], fr[batch]
        point, _ = model.issue(x, rates, cuts=(int(cut),))
        y = target_suffix(x, (int(cut),))
        mse = (point - y).square().mean((0, 2, 3, 4))
        loss = mse.mean() / UNIT**2
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        enc = model.encoder[0].weight.grad.norm()
        if step == 4:
            assert grad.item() > 0 and enc.item() > 0
        opt.step()
        values = torch.cat((mse.detach(), torch.stack((loss.detach(), grad, enc)))).detach().cpu().tolist()
        assert np.isfinite(values).all()
        log.append((step, cut, *values))
        if step in CHECKS:
            val.append(prefix_evidence(model.eval(), *held, step))
            model.train()
            print(f"prefix {seed} {step} MSE {mse.mean().item():.7f} elapsed {perf_counter()-start:.1f}s", flush=True)
    log_file = root / "prefix_train.csv"
    pd.DataFrame(log, columns=("step", "cut", "lead1", "lead2", "lead3", "lead4",
                               "loss", "gradient", "encoder_gradient")).to_csv(log_file, index=False)
    val_file = root / "prefix_validation.csv.gz"
    pd.concat(val, ignore_index=True).to_csv(val_file, index=False, compression=COMPRESS)
    torch.save(model.state_dict(), file)
    write(receipt, dict(steps=INNER_STEPS, cuts=list(map(int, cuts)), trainable_parameters=sum(v.numel() for v in model.parameters()),
                        online_coefficients=model.readout.numel(), new_native_denoises=0,
                        products={p.name: digest(p) for p in (log_file, val_file, file)}))
    return model.eval()


class Panel:
    def __init__(self, name, seed):
        obs, self.idx = load(name, past_only=True)
        self.x = obs["x"].cuda()
        self.rates = self.x.new_tensor(self.idx.rate.to_numpy())
        self.a, self.h = (obs["anchors"][seed][k].cuda() for k in ("A", "H"))
        self.b = obs["references"]["native"].cuda()
        self.past = obs["past_issues"].cuda()
        self.meta = self.idx[list(KEYS)].to_dict("records")
        self.name = name

    def prefix(self):
        return low(self.x), self.rates, self.idx

    def target(self):
        import build_issue
        location = build_issue.CACHE / f"{self.name}-target.pt"
        assert digest(location) == read_json(PREVIOUS / "archive.json")["panels"][self.name]["target"]
        scored = torch.load(location, map_location="cpu", weights_only=False)
        assert scored["rows"] == self.idx.to_dict("records")
        self.truth = scored["y"].cuda()
        verify_clock(self.idx, dict(x=self.x, y=self.truth))

    @torch.no_grad()
    def prepare(self, prefix, seed):
        stem = ANCHORS / str(seed)
        coef = read_json(stem / "lock.json")["coefficients"]
        blends = [coef[str(r)] for r in (1, 2)]
        model = anchor_model(seed)
        self.reference, self.direction, self.blend, self.query, self.tokens = [], [], [], [], []
        self.features = {arm: [] for arm in ARMS}
        for ids in np.array_split(np.arange(len(self.x)), np.arange(8, len(self.x), 8)):
            q, raw, direction, blend, frozen = anchor_fields(self.x[ids], self.a[ids], self.h[ids], self.b[ids],
                                                            self.rates[ids], self.past[ids], blends, model)
            extra, observed = context(prefix, self.x[ids], frozen, self.rates[ids])
            self.reference.append(frozen)
            self.direction.append(direction)
            self.blend.append(blend)
            self.query.append(q)
            self.tokens.append(torch.cat((raw, observed), dim=2))
            for arm, field in extra.items():
                self.features[arm].append(field)
        for k in ("reference", "direction", "blend", "query", "tokens"):
            setattr(self, k, torch.cat(getattr(self, k)))
        self.features = {arm: torch.cat(v) for arm, v in self.features.items()}

    def predict(self, model, mode, i):
        return model(torch.cat((self.query[i], self.features[mode][i]), dim=1),
                     self.tokens[i], self.reference[i], self.direction[i])

    @torch.no_grad()
    def issue(self, model, mode):
        ids = np.arange(len(self.x))
        return torch.cat([self.predict(model, mode, i)[0]
                          for i in np.array_split(ids, np.arange(8, len(ids), 8))])

    def score(self, name, p, step):
        return [dict(a, checkpoint=step) for a in rows(self.meta, name, p, self.truth, self.reference)]


def fit_head(arm, seed, root, fit, held, batch, scale):
    dst = root / arm
    dst.mkdir(exist_ok=True)
    receipt = dst / "receipt.json"
    if receipt.exists():
        data = read_json(receipt)
        assert all(digest(dst/k) == v for k, v in data["products"].items())
        return data
    torch.manual_seed(seed)
    model = AdaptHead().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0005)
    log, val, saved = [], [], []
    start = perf_counter()
    for step, ids in enumerate(batch, 1):
        opt.zero_grad(set_to_none=True)
        p, z = fit.predict(model, arm, ids)
        d = p - fit.reference[ids]
        if step == 1:
            assert torch.equal(p, fit.reference[ids])
        mse = (p - fit.truth[ids]).square().mean((1, 3, 4))
        loss = (mse.mean(1) / scale[ids]).mean()
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 3)
        query_grad = model.query[0].weight.grad.norm()
        support_grad = model.encoder[0].weight.grad.norm()
        if step == 4:
            assert min(query_grad.item(), support_grad.item()) > 0
        opt.step()
        values = torch.stack((loss, mse.mean(), mse[:, 0].mean(), mse[:, :5].mean(), mse[:, -5:].mean(),
                              d.square().mean(), z.var(), grad, query_grad, support_grad)).detach().cpu().tolist()
        assert np.isfinite(values).all()
        log.append((step, *values))
        if step in STEPS:
            point = held.issue(model.eval(), arm)
            val.extend(held.score(arm, point, step))
            file = dst / f"step{step}.pt"
            torch.save(model.state_dict(), file)
            saved.append(file)
            model.train()
            print(f"{arm} {seed} {step} MSE {values[1]:.7f} elapsed {perf_counter()-start:.1f}s", flush=True)
    train_file = dst / "train.csv"
    pd.DataFrame(log, columns=("update", "loss", "mse", "first", "early5", "late5", "delta_energy",
                               "latent_var", "gradient", "query_gradient", "support_gradient")).to_csv(train_file, index=False)
    raw = dst / "validation.csv.gz"
    pd.DataFrame(val).to_csv(raw, index=False, compression=COMPRESS)
    value = dict(arm=arm, seed=seed, steps=len(batch), parameters=sum(v.numel() for v in model.parameters()),
                 samples_per_update=len(batch[0]), zero_delta=True, step4_gradients=log[3][-2:],
                 products={p.name: digest(p) for p in [*saved, train_file, raw]})
    write(receipt, value)
    return value


def main(seed):
    configure()
    root = OUT / str(seed)
    root.mkdir(exist_ok=True, parents=True)
    fit, held = [Panel(n, seed) for n in ("fit", "source_held")]
    batches = schedule(fit.idx, seed, STEPS[-1])
    draw = root / "draws.csv"
    pd.DataFrame([dict(step=k, position=int(i), file=fit.idx.file.iloc[i], rate=fit.idx.rate.iloc[i])
                  for k, inds in enumerate(batches, 1) for i in inds]).to_csv(draw, index=False)
    spec = dict(archive=digest(PREVIOUS / "archive.json"), code=digest(Path(__file__)),
                model=digest(HERE / "prefix_model.py"), protocol=digest(HERE / "PROTOCOL.md"),
                span=digest(SPAN / str(seed) / "observed/receipt.json"), draws=digest(draw),
                anchor=digest(ANCHORS / str(seed) / "lock.json"), independent_confirmation_opened=0)
    lock = root / "lock.json"
    if lock.exists():
        assert read_json(lock) == spec
    else:
        write(lock, spec)
    prefix = fit_prefix(seed, root, batches, fit.prefix(), held.prefix())
    for p in (fit, held):
        p.prepare(prefix, seed)
        p.target()
    scales = fit.idx.assign(var=(fit.truth - fit.reference).square().mean((1, 2, 3, 4)).cpu().numpy())
    scales = scales.groupby(["file", "rate"])["var"].mean().groupby("rate").mean()
    scale = fit.x.new_tensor(fit.idx.rate.map(scales).to_numpy())
    models = {arm: fit_head(arm, seed, root, fit, held, batches, scale) for arm in ARMS}
    assert len({m["parameters"] for m in models.values()}) == 1
    write(root / "freeze.json", dict(seed=seed, lock=digest(lock), prefix=digest(root / "prefix.json"),
          arms={k: digest(root / k / "receipt.json") for k in ARMS}, step=600,
          fixed_scales=scales.to_dict(), new_native_denoises=0, independent_confirmation_opened=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=SEEDS, default=42)
    main(p.parse_args().seed)
