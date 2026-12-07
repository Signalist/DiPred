"""Compare the two physical clocks and spatial views at shared positions."""
import argparse
import hashlib

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

from acquire_poitiers import sha_file, write
from analyze_alignment import render
from issue_view import COMMON, GRID, PLAN, ROOT, STRIDES, VIEWS, area, artifact, central_crop, raw_fields
from register_modality import register
from ridge_data import FOLDS, features
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP, METRICS, measurements
from train_ridge import RUNS, SEEDS, Residual, inputs

ISSUE = ROOT / "issue.json"
OUT = ROOT / "scores"
PAIRS = (
    ("history_with_native", "history_without_native"),
    ("history_with_native", "ordinary_ridge"),
    ("history_without_native", "strong_state_history"),
    ("rec_aligned", "par_aligned"),
    ("rec_aligned", "rec_reflected"),
    ("par_aligned", "par_reflected"),
    ("full", "ordinary_ridge"),
    ("history_with_native", "simple_refit"),
)
VARS = ("native", "ordinary_ridge", "strong_state_history", "simple_refit", "strong_direct", "prior_final")
SEED_VARS = ("full", "fit_blend", "rec_aligned", "rec_reflected", "par_aligned", "par_reflected")


def restore(seed, fold, arm, registry):
    path = RUNS / f"history_anchor_{arm}_{seed}_{fold}" / "step320.pt"
    assert sha_file(path) == registry["head_weights"][f"{seed}_{fold}_{arm}"]
    model = Residual().cuda().eval()
    model.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return model


def share_model_fold(record):
    matches = [j for j, part in enumerate(FOLDS) if int(record["group"]) in part]
    assert len(matches) == 1
    return matches[0]


def spatial_average(x):
    return F.avg_pool3d(x, (1,3,3), stride=1, padding=(0,1,1), count_include_pad=False)


def lead_measure(record, issued, models, cuts, y, times, band):
    fold = share_model_fold(record)
    valid = torch.ones((len(y), *y.shape[2:]), dtype=torch.bool)
    result = []
    for view in VIEWS:
        rows = [r for r in issued["rows"] if r["view"] == view]
        assert [(r["boundary"], r["stride"]) for r in rows] == cuts
        t = np.array([r["observed_end_s"] for r in rows])
        assert np.allclose(times[:, 0] - t, np.array([.005*r["stride"] for r in rows]), atol=2e-5)
        forecasts = issued["predictions"][view]
        x = issued["data"][view].cuda()
        center = forecasts["strong_state_history"].cuda()
        native = forecasts["native"].cuda()
        strict = torch.stack([forecasts[f"{s}_strict_full"] for s in SEEDS]).mean(0).cuda()
        z = features(x, center, strict, native, torch.full((len(x),), 2, device=x.device))
        for seed in SEEDS:
            shared = {k: forecasts[k] for k in VARS}
            shared.update({k: forecasts[f"{seed}_{k}"] for k in SEED_VARS})
            for arm in ("with_native", "without_native"):
                model = models[(seed, fold, arm)]
                shared[f"history_{arm}"] = (center + model(inputs(z, arm))).cpu()
            for name, forecast in shared.items():
                if view == "complete":
                    frame = central_crop(forecast).contiguous()
                else:
                    frame = area(forecast, COMMON)
                leads = measurements(rows, name, seed, band(frame), y, valid)
                for j, (row, (_, stride)) in enumerate(zip(rows, cuts)):
                    block = leads[j*20:(j+1)*20]
                    for k, entry in enumerate(block):
                        assert entry["file"] == row["file"] and entry["lead"] == k+1
                        entry.update(view=view, stride=stride, boundary=row["boundary"], actual_target_s=times[j,k],
                                     raw_tick=(k+1)*stride)
                result.extend(leads)
    return result


def summary(raw):
    out = []
    for scope, subset, metrics in (
        ("all_20", raw, METRICS),
        ("common_physical_leads", raw[raw.raw_tick.isin((56, 112))], ("mse",)),
    ):
        for (view, stride), cell in subset.groupby(["view", "stride"]):
            for seed, group in ((0, cell), *cell.groupby("seed")):
                for metric in metrics:
                    wide = group.groupby(["group", "file", "arm"])[metric].mean().unstack()
                    assert len(wide) == 16
                    for arm, reference in PAIRS:
                        pair = wide[[arm, reference]]
                        out.append(dict(scope=scope, view=view, stride=stride, seed=seed, metric=metric,
                                        arm=arm, reference=reference, wins=int(pair[arm].lt(pair[reference]).sum()),
                                        **boot(pair, gain)))
    return pd.DataFrame(out)


def effect_difference(values):
    return 100 * ((1 - values[..., 0]/values[..., 1]) - (1 - values[..., 2]/values[..., 3]))


def interactions(raw):
    cases = (
        ("clock_full", ("complete",7), ("complete",8)),
        ("clock_crop", ("cropped",7), ("cropped",8)),
        ("view_at_035", ("cropped",7), ("complete",7)),
        ("view_at_040", ("cropped",8), ("complete",8)),
    )
    pairs = (PAIRS[0], PAIRS[3], PAIRS[4], PAIRS[5])
    result = []
    for scope, part in (("all_20",raw), ("common_physical_leads",raw[raw.raw_tick.isin((56,112))])):
        for metric in (("mse","dynamic") if scope=="all_20" else ("mse",)):
            pooled = part.groupby(["group","file","view","stride","arm"])[metric].mean().unstack(["view","stride","arm"])
            for label, candidate, control in cases:
                for arm, ref in pairs:
                    columns = [(*candidate,arm), (*candidate,ref), (*control,arm), (*control,ref)]
                    estimate = boot(pooled[columns], effect_difference)
                    del estimate["candidate_mse"], estimate["reference_mse"]
                    result.append(dict(scope=scope, metric=metric, contrast=label, arm=arm, reference=ref, **estimate))
    return pd.DataFrame(result)


@torch.no_grad()
def main(low_pass):
    torch.set_num_threads(4)
    folder = ROOT/"low_pass" if low_pass else OUT
    target_path = ROOT/("target_low_pass.json" if low_pass else "target.json")
    def exact(x):
        return x
    band = spatial_average if low_pass else exact
    panel = register()["original_records"]
    proof, registry = read_json(ISSUE), read_json(PLAN)
    assert proof["registry"] == sha_file(PLAN) and proof["target_frames_read"] == 0
    assert proof["new_denoises"] == 384 and proof["windows"] == 128
    models = {(seed, f, a): restore(seed, f, a, registry) for seed in SEEDS
              for f in range(len(FOLDS)) for a in ("with_native", "without_native")}
    reduction, labels, leads = [], [], []
    for record, bound in zip(panel, proof["records"]):
        path = artifact(record)
        assert bound["file"] == record["file"] and sha_file(path) == bound["tensor"]
        issued = torch.load(path, map_location="cpu", weights_only=False)
        cuts, raw, times = raw_fields(record, "target")
        core = central_crop(raw)
        y = band(area(core, COMMON))
        approximation = band(area(area(core, GRID), COMMON))
        for fine, coarse in ((0,1),(2,3)):
            assert np.array_equal(times[fine, [7,15]], times[coarse, [6,13]])
            assert torch.equal(y[fine, :, [7,15]], y[coarse, :, [6,13]])
        for j, (boundary, stride) in enumerate(cuts):
            mse = (y[j]-approximation[j]).double().square().mean().item()
            reduction.append(dict(file=record["file"], group=int(record["group"]), boundary=boundary,
                                  stride=stride, oracle_grid_roundtrip_mse=mse))
            labels.append(dict(file=record["file"], stride=stride, boundary=boundary,
                               issue_tensor=bound["tensor"], target_sha=hashlib.sha256(y[j].numpy().tobytes()).hexdigest()))
        leads.extend(lead_measure(record, issued, models, cuts, y, times, band))
        print(record["file"], "scored", flush=True)
    raw = pd.DataFrame(leads)
    index = ["file","boundary","stride","view","seed","arm"]
    assert raw.groupby(index).lead.nunique().eq(20).all() and not raw.duplicated([*index,"lead"]).any()
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    folder.mkdir(exist_ok=True)
    write(target_path, dict(issue=sha_file(ISSUE), comparison_grid=list(COMMON), records=labels))
    raw.to_csv(folder/"physical_leads.csv.gz", index=False, compression=GZIP)
    summary(raw).to_csv(folder/"paired.csv", index=False)
    interactions(raw).to_csv(folder/"interactions.csv", index=False)
    pd.DataFrame(reduction).to_csv(folder/"projection.csv", index=False)
    curves = raw.groupby(["file","view","stride","arm","lead"]).mse.mean()
    curves = curves.groupby(level=["view","stride","arm","lead"]).mean().reset_index()
    curves.to_csv(folder/"curves.csv", index=False)
    if not low_pass:
        for (view, stride), part in curves.groupby(["view","stride"]):
            frame = part.pivot(index="lead", columns="arm", values="mse")
            render(frame, dict(native="Native", ordinary_ridge="Frozen ridge",
                              history_with_native="History with Native", history_without_native="Zero Native",
                              rec_aligned="Recurrent", par_aligned="Parallel"), folder/f"{view}_{stride}")
        pngs = list(folder.glob("*.png"))
        assert len(pngs) == 8 and all(Image.open(p).size == (1500,600) for p in pngs)
    write(folder/"receipt.json", dict(code=sha_file(__file__), issue=sha_file(ISSUE), target=sha_file(target_path),
           spatial_average=low_pass, lead_rows=len(raw),
           products={p.name:sha_file(p) for p in folder.iterdir() if p.suffix!=".json"}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--low-pass", action="store_true")
    main(p.parse_args().low_pass)
