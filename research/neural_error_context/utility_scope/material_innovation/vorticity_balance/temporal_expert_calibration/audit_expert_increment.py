"""Measure exact in-span and free-velocity contributions without choosing test outputs."""

from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from expert_model import calibrate, mix
from fit_crossfit_experts import OUT as EXPERTS
from fit_expert_readout import OUT as READOUT, bind, restore
from fit_mixed_native import KEYS, packed, select
from fit_temporal_coverage import old_bundles
from probe_repeatability import PANEL_NAMES, load_panels
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json

ROOT = Path(__file__).resolve().parent


def terms(meta, truth, fixed, in_span, extra):
    error, change = truth - fixed, in_span - fixed

    def split(q):
        return q - q.mean(dim=2, keepdim=True)

    result = []
    dimensions = (1, 2, 3, 4)
    for view, (y, c, d) in (
        ("full", (error, change, extra)),
        ("dynamic", tuple(split(q) for q in (error, change, extra))),
        ("first", tuple(q[:, :, :1] for q in (error, change, extra))),
        ("late5", tuple(q[:, :, -5:] for q in (error, change, extra))),
    ):
        dots = (2*(y*c).mean(dimensions), 2*(y*d).mean(dimensions),
                c.square().mean(dimensions), d.square().mean(dimensions), 2*(c*d).mean(dimensions))
        full = y.square().mean(dimensions) - (y-c-d).square().mean(dimensions)
        base = y.square().mean(dimensions)
        actual = dots[0] + dots[1] - dots[2] - dots[3] - dots[4]
        assert torch.allclose(full, actual, atol=2e-8, rtol=3e-5)
        labels = ("twice_dot_mixture", "twice_dot_free", "mixture_energy", "free_energy", "cross", "net_reduction", "base_mse")
        values = [s.cpu().numpy() for s in (*dots, actual, base)]
        result.append(meta.assign(view=view, **dict(zip(labels, values))))
    return result


@torch.inference_mode()
def run():
    panels, encoded, data = load_panels()
    more, previous = old_bundles()
    block = packed((*encoded, more))
    parent = EXPERTS / "42" / "receipt.json"
    expert = read_json(parent)
    path = CACHE / expert["forecast_cache"]
    assert sha_file(path) == expert["forecast_sha256"]
    saved = torch.load(path, map_location="cpu", weights_only=False)["folds"]
    heads = READOUT / "42"
    metadata = read_json(heads / "receipt.json")["fits"]
    scores = []
    for fold, held in enumerate(FOLDS):
        d = saved[fold]
        sample = select(block, pd.DataFrame(d["sources"], columns=KEYS))
        points = d["train_points"].cuda()
        r = torch.as_tensor(sample["rows"].rate.to_numpy(), dtype=torch.long, device=points.device)
        static = calibrate(points, sample["y"], r)[0]
        selected = f"{fold}/signed"
        loc = heads / selected
        assert sha_file(loc / "receipt.json") == metadata[selected]
        net = restore(loc, 480)
        for scope, packet, features in zip(PANEL_NAMES, panels, encoded):
            _, j = fold_arrays(packet["rows"].to_dict("records"), held)
            q = d["outer"][scope]
            index = packet["rows"].iloc[j][KEYS]
            assert index.to_dict("records") == q["keys"]
            rows = dict(rows=index, features=tuple(u[j] for u in features["features"]))
            objects = [("outer", scope, rows, q["points"].cuda(), packet["y"][j])]
            if scope == PANEL_NAMES[0]:
                objects.append(("fit", "mixed_train", sample, points, sample["y"]))
            for status, label, source, ensemble, targets in objects:
                pack = bind(source, ensemble, static)[0]
                offset = 0
                for x in zip(*(u.split(8) for u in (*pack, targets))):
                    history, errors, current, experts, prior, truth = x
                    output, _, weights, free = net(history, errors, current, experts, prior, "signed")
                    conditional = mix(experts, weights)
                    baseline = mix(experts, prior)
                    assert torch.allclose(conditional + free, output, atol=1e-8, rtol=2e-7)
                    rows = source["rows"][KEYS].iloc[offset:offset+len(output)]
                    tags = rows.assign(sample=status, scope=label, outer_fold=fold)
                    scores.extend(terms(tags, truth, baseline, conditional, free))
                    offset += len(output)
    result = pd.concat(scores, ignore_index=True)
    path = ROOT / "expert_increment_decomposition.csv"
    result.to_csv(path, index=False)
    numeric = ["twice_dot_mixture", "twice_dot_free", "mixture_energy", "free_energy", "cross", "net_reduction", "base_mse"]
    mean = result.groupby(["sample", "scope", "view", "file"])[numeric].mean().groupby(level=[0, 1, 2]).mean()
    ratios = 100 * mean.div(mean.base_mse, axis=0)
    ratios.to_csv(ROOT / "expert_increment_summary.csv")
    print(ratios.xs("full", level="view").round(5).to_string(), flush=True)
    write(ROOT / "expert_increment_receipt.json", dict(code=sha_file(__file__), experts=sha_file(parent), data=data,
          previous=previous, readout=sha_file(heads / "receipt.json"), new_native_denoises=0, new_confirmation_opened=0,
          products={n: sha_file(ROOT / n) for n in (path.name, "expert_increment_summary.csv")}))


if __name__ == "__main__":
    run()
