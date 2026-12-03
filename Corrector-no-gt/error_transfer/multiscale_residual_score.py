"""Compare autonomous rollouts and the signed residual estimates at fixed physical scales."""
import argparse
import json

import pandas as pd
import torch

from flow import CHECKPOINT, Native, sha
from .conditional_window_score import rollout_rows
from .data import Episodes, groups
from .full_residual import draw
from .history_perturbation_score import aggregate, outpath, runtime, score, summarize
from .matched_full_score import KEYS, load
from .multiscale_residual import ARMS, FRAMES, LEARNERS, R, TAG, plan_for, time_basis, trained
from .output_residual_score import save
from .parent_innovation_denoising_score import gain_difference
from .six_window_feedback import LEADS

BATCH = 4
ANCHORS = ("ordered", "interleaved", "field", "simple", "parent")
FIT_BATCHES = 16


class NativeOnly:
    def prepare(self, prefix):
        return None

    def issue(self, native, context, history, t):
        prediction = draw(native, history)
        zero = torch.zeros_like(prediction)
        return prediction, zero, zero


def model_for(native, seed, arm, last=False, tag=TAG):
    assert tag == TAG
    if arm in ARMS:
        return trained(native, seed, arm, last)
    assert arm == "parent"
    model, digest, size = load(native, "independent", seed)
    return model, dict(seed=seed, arm=arm, sha256=digest, size=size)


def three_way(native, dev, seeds):
    no_corrector = R / f"{TAG}_no_corrector_parts.csv.gz"
    checksum = sha(CHECKPOINT)
    if no_corrector.is_file():
        native_rows = pd.read_csv(no_corrector)
        assert len(native_rows) == 144 and native_rows.weight_sha256.eq(checksum).all() and native_rows.batch_size.eq(BATCH).all()
    else:
        rows, _ = rollout_rows(native, dev, NativeOnly())
        save(rows, no_corrector, dict(sha256=checksum))
        native_rows = pd.read_csv(no_corrector)
    detail = []
    for seed in seeds:
        merged = native_rows[KEYS + ["mse"]].rename(columns={"mse": "no_corrector"})
        for arm in ("simple", "ordered"):
            path = outpath(seed, arm, "normal", "parts", TAG)
            data = pd.read_csv(path)
            assert len(data) == 144 and data.weight_sha256.eq(trained(None, seed, arm)[1]["sha256"]).all()
            merged = merged.merge(data[KEYS + ["mse"]].rename(columns={"mse": arm}), on=KEYS, validate="one_to_one")
        for (lo, hi), rows in merged.groupby(["lo", "hi"]):
            scores = aggregate(rows, ["no_corrector", "simple", "ordered"])
            for condition, m in [("equal_Re", scores.mean()), *scores.iterrows()]:
                detail.append(dict(seed=seed, lo=lo, hi=hi, condition=condition, **m.to_dict()))
    pd.DataFrame(detail).to_csv(R / f"{TAG}_three_way.csv", index=False)


def fixed_checkpoints(native, dev, seeds):
    rows = []
    for seed in seeds:
        tables = {}
        for arm in ARMS:
            _, selected = model_for(native, seed, arm)
            net, last = model_for(native, seed, arm, True)
            if selected["selected"] == last["steps"]:
                path = outpath(seed, arm, "normal", "parts", TAG)
                expected = selected["sha256"]
            else:
                path = outpath(seed, arm, "last", "parts", TAG)
                expected = last["sha256"]
                if not path.is_file():
                    score_rows, _ = rollout_rows(native, dev, net)
                    save(score_rows, path, last)
            table = pd.read_csv(path)
            assert len(table) == 144 and table.batch_size.eq(BATCH).all() and table.weight_sha256.eq(expected).all()
            tables[arm] = table.groupby(["condition", "file", "lo", "hi"]).mse.mean()
        frame = pd.DataFrame(tables)
        for (lo, hi), group in frame.groupby(level=["lo", "hi"]):
            for control in ARMS[1:]:
                values = (-group).assign(field_energy=group[control])
                rows.append(dict(seed=seed, lo=lo, hi=hi, candidate="ordered", control=control,
                                 **gain_difference(values, "ordered", control)))
    pd.DataFrame(rows).to_csv(R / f"{TAG}_fixed_paired.csv", index=False)


def scales(predicted, target, basis, tags, anchor):
    def project(field):
        ordered = field.transpose(1, 2).flatten(2)
        return torch.matmul(basis, ordered)
    p, y, diff = (project(x) for x in (predicted, target, predicted-anchor))
    values = []
    for band, indices in tags.items():
        a, b = p[:, indices], y[:, indices]
        values.append((band, torch.stack(((a-b).square().mean((1,2)), b.square().mean((1,2)),
                                          (a*b).mean((1,2)), a.square().mean((1,2)),
                                          diff[:, indices].square().mean((1,2))), dim=1)))
    delta = predicted[:, :, 4:] - predicted[:, :, :-4]
    truth = target[:, :, 4:] - target[:, :, :-4]
    base = anchor[:, :, 4:] - anchor[:, :, :-4]
    axes = (1, 2, 3, 4)
    values.append(("four_frames", torch.stack(((delta-truth).square().mean(axes),truth.square().mean(axes),
                                              (delta*truth).mean(axes),delta.square().mean(axes),
                                              (delta-base).square().mean(axes)),dim=1)))
    return values


@torch.inference_mode()
def common(native, data, seed, role):
    models = {arm: model_for(native, seed, arm, arm in ARMS) for arm in ANCHORS}
    parent = models["parent"][0]
    basis, _, widths = time_basis(tuple(range(FRAMES)))
    tags = {f"span_{n}": (widths == n).nonzero(as_tuple=True)[0].tolist()
            for n in sorted(set(widths.tolist()))}
    tags["full"] = list(range(FRAMES))
    tags["mean"] = [0]
    tags["span_20"] = [i for i in tags["span_20"] if i]
    basis = basis.to("cuda", dtype=torch.float32)
    inputs = []
    labels = []
    native_calls = 0
    records = []

    def tap(_, args):
        if not labels:
            assert args[0].count_nonzero() == 0
        labels.append(int(args[1][0]))

    def feature(_, args):
        inputs.append(args[0])

    if role == "fit":
        batches = [(i, rows, burn, (burn+LEADS)*20) for i, (rows,burn) in enumerate(plan_for(data, seed)[:FIT_BATCHES])]
    else:
        batches = [(i, rows, 0, 200) for i, rows in enumerate(groups(data.cases(200, "dev"), BATCH))]
    stage = native.net.net.register_forward_pre_hook(tap)
    decoder = native.net.net.out.register_forward_pre_hook(feature)
    try:
        for i, batch, burn, horizon in batches:
            sequence = data.load(batch, horizon)
            h = sequence[:, :, :20].contiguous()
            contexts = {arm: model.prepare(h) for arm, (model, _) in models.items()}
            keys = [dict(file=row["file"], condition=row["re"], origin=row["start"], batch=i) for row in batch]
            for t in range(0, horizon, 20):
                labels.clear()
                inputs.clear()
                raw, a, b = parent.issue(native, contexts["parent"], h, t)
                assert labels == [99, 66, 33, 0] and len(inputs) == 4
                native_calls += len(batch)*4
                if t >= burn*20:
                    truth = sequence[:, :, 20+t:40+t] - raw
                    last_feature = inputs[-1]
                    predictions = {"parent": a+b}
                    for arm in ARMS:
                        result = models[arm][0](contexts[arm], h, raw, t, last_feature)
                        predictions[arm] = result if arm == "simple" else result[0]+result[1]

                    # Keep the fitted weights and raw input fixed while replacing only the
                    # layout or removing coarser context from the coefficient interaction.
                    net = models["ordered"][0]
                    block = net.blocks[-1]
                    original = block.basis, block.parents, block.norm
                    try:
                        for arm in ("interleaved", "field"):
                            alternate = models[arm][0].blocks[-1]
                            block.basis, block.parents, block.norm = alternate.basis, alternate.parents, alternate.norm
                            x, y = net(contexts["ordered"], h, raw, t, last_feature)
                            predictions[f"swap_{arm}"] = x+y
                        block.basis, block.norm = original[0], original[2]
                        block.parents = torch.arange(FRAMES, device=h.device)
                        x, y = net(contexts["ordered"], h, raw, t, last_feature)
                        predictions["self_context"] = x+y
                    finally:
                        block.basis, block.parents, block.norm = original

                    for arm, delta in predictions.items():
                        for band, values in scales(delta, truth, basis, tags, predictions["ordered"]):
                            for key, m in zip(keys, values.tolist()):
                                records.append(dict(**key, t=t, seed=seed, role=role, arm=arm, scale=band,
                                                    mse=m[0], energy=m[1], dot=m[2], pred_energy=m[3], delta_energy=m[4]))
                h = (raw+a+b).contiguous()
    finally:
        decoder.remove()
        stage.remove()
    assert native_calls == sum(len(rows)*4*(h//20) for _, rows, _, h in batches)
    return records, dict(seed=seed, role=role, native_calls=native_calls, batches=len(batches),
                         checkpoints={arm: meta["sha256"] for arm, (_, meta) in models.items()})


def summarize_scales(data):
    scores, paired = [], []
    for (seed, role, scale), d in data.groupby(["seed","role","scale"]):
        if role == "dev":
            d = d[d.t.ge(20)]
        for arm, q in d.groupby("arm"):
            levels = aggregate(q, ["mse", "energy", "dot", "pred_energy", "delta_energy"])
            for condition, m in [("equal_Re", levels.mean()), *levels.iterrows()]:
                cosine = m["dot"] / (m.energy*m.pred_energy)**.5 if m.energy*m.pred_energy > 0 else 0.
                scores.append(dict(seed=seed, role=role, scale=scale, arm=arm, condition=condition,
                                   explained_pct=100*(1-m.mse/m.energy), cosine=cosine,
                                   change_energy_pct=100*m.delta_energy/m.energy, **m.to_dict()))
        fields = d.groupby(["condition","file","arm"]).mse.mean().unstack("arm")
        for control in set(fields.columns)-{"ordered"}:
            q = (-fields).assign(field_energy=fields[control])
            paired.append(dict(seed=seed, role=role, scale=scale, candidate="ordered", control=control,
                               **gain_difference(q,"ordered",control)))
    pd.DataFrame(scores).to_csv(R / f"{TAG}_scales.csv", index=False)
    pair_table = pd.DataFrame(paired).sort_values(["seed","role","scale","control"])
    pair_table.to_csv(R / f"{TAG}_scales_paired.csv", index=False)
    print(pair_table[pair_table.scale.isin(("full", "four_frames", "span_10"))].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=("score", "summary", "runtime", "scales"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42,))
    options = parser.parse_args()
    if options.task == "summary":
        summarize(options.seeds, TAG, LEARNERS, model_for)
        raise SystemExit
    native = Native()
    dev = Episodes("dipred", "dev")
    if options.task == "scales":
        source = Episodes("dipred", "fit")
        rows, info = [], []
        for seed in options.seeds:
            for role, data in (("fit", source), ("dev", dev)):
                found, budget = common(native, data, seed, role)
                rows.extend(found)
                info.append(budget)
        table = pd.DataFrame(rows)
        table.to_csv(R / f"{TAG}_scales_files.csv.gz", index=False)
        (R / f"{TAG}_scales_budget.json").write_text(json.dumps(info, indent=2)+"\n")
        summarize_scales(table)
    else:
        for seed in options.seeds:
            task = score if options.task == "score" else runtime
            task(native, dev, seed, TAG, LEARNERS, model_for)
        if options.task == "score":
            three_way(native, dev, options.seeds)
            fixed_checkpoints(native, dev, options.seeds)
