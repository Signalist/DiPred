"""Cross-fit current-trajectory velocity increments against measured strong-model errors."""
import json
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


BANDS = ("coarse4", "detail2to4", "detail1to2")


def center(x):
    return x - x.mean(2, keepdim=True)


def block_average(x, scale):
    n, c, t, height, width = x.shape
    small = F.avg_pool2d(x.flatten(1, 2), scale)
    return small.repeat_interleave(scale, -1).repeat_interleave(scale, -2).reshape(n, c, t, height, width)


def increments(b):
    time = torch.arange(b.size(2), device=b.device)
    lags = [b.index_select(2, (time + lag).clamp(0, 19)) - b for lag in (-4, -1, 1, 4)]
    # Streamwise neighbors of the short backward difference, with fixed edge extension.
    old = F.pad(lags[1].flatten(1, 2), (2, 2, 0, 0), mode="replicate").reshape(
        len(b), 2, 20, b.size(3), b.size(4)+4)
    return center(torch.cat(lags + [old[..., :-4], old[..., 4:]], 1))


def grams(b, issued, truth):
    extra = increments(b)
    # Flip the complete auxiliary fields on the lead axis. Each feature retains
    # its spatial pattern and energy. The current fields are identical in both arms.
    fields = torch.cat([center(issued), center(b), extra, extra.flip(2), center(truth-issued)], 1)
    return band_grams(fields, truth-issued)


def band_grams(fields, error):
    low, middle = block_average(fields, 4), block_average(fields, 2)
    matrices = []
    for part in (low, middle-low, fields-middle):
        flat = part.flatten(2).double()
        matrices.append(flat @ flat.transpose(1, 2) / flat.size(2))
    result = torch.stack(matrices, 1)
    target_power = result[..., -2:, -2:].diagonal(dim1=-2, dim2=-1).mean(-1).sum(1)
    torch.testing.assert_close(target_power, center(error).square().mean((1,2,3,4)).double(),
                               rtol=2e-6, atol=1e-12)
    return result.cpu().numpy()


def feature_ids(arm):
    current = list(range(4))
    if arm == "current":
        return current
    start = 4 if arm == "ordered" else 16
    return current + list(range(start, start+12))


@torch.inference_mode()
def collect(feature_grams=None):
    ds = Episodes("dipred", "fit")
    model = Forecast()
    sampler = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = sampler
    data, index = [], []
    for seed in (42, 7):
        for batch in groups(ds.cases(200, "fit", seed), 5):
            seq = ds.load(batch, 100)
            x = seq[:, :, :20].contiguous()
            draws = []
            def count(_, args):
                draws.extend(args[1][:1].cpu().tolist())
            hook = sampler.native.net.net.register_forward_pre_hook(count)
            last = x
            def observe(t, history, v):
                nonlocal last
                assert torch.equal(history, last)
                last = v
                if t not in (0, 20, 40, 80):
                    return
                y = seq[:, :, 20+t:40+t]
                if feature_grams is None:
                    data.append(grams(sampler.field, v, y))
                else:
                    data.append(feature_grams(x, history, sampler.field, v, y))
                mse = (y-v).square().mean((1,2,3,4)).cpu().tolist()
                index.extend(dict(seed=seed, file=r["file"], condition=r["re"], origin=r["start"],
                                  t=t, mse=value) for r,value in zip(batch, mse))
            try:
                predict_without_source_donors(model, x, 5, batch, observe)
            finally:
                hook.remove()
            assert draws == [99, 66, 33, 0]*5
        print("collected", seed, flush=True)
    return pd.DataFrame(index), np.concatenate(data)


def train_and_test(d, matrices, readouts=None):
    if readouts is None:
        readouts = {arm:feature_ids(arm) for arm in ("current","reverse","ordered")}
    scores, weights = [], []
    regimes = sorted(d.condition.unique())
    assert len(regimes) == 10 and not d.duplicated(["seed","file","origin","t"]).any()
    for (seed, t), block in d.groupby(["seed", "t"]):
        for fold in range(5):
            held = set(regimes[fold::5])
            fit = block[~block.condition.isin(held)]
            test = block[block.condition.isin(held)]
            assert not set(fit.file) & set(test.file)
            # Average origins inside files and files within Re, then weight Re equally.
            mass = 1 / (fit.groupby("file").file.transform("size") *
                        fit.groupby("condition").file.transform("nunique") * fit.condition.nunique())
            pooled = np.einsum("i,ibxy->bxy", mass.to_numpy(), matrices[fit.index])
            for k, band in enumerate(BANDS):
                m = matrices[test.index, k]
                for arm,ids in readouts.items():
                    xx = pooled[k][np.ix_(ids, ids)]
                    xy = pooled[k][ids, -2:]
                    ridge = .03*np.maximum(np.diag(xx), np.diag(xx).mean()*.001)
                    w = np.linalg.solve(xx + np.diag(ridge) + np.eye(len(ids))*1e-17, xy)
                    pred_power = .5*np.einsum("fc,nfg,gc->n", w, m[:,ids][:,:,ids], w)
                    dot = .5*np.einsum("fc,nfc->n", w, m[:,ids,-2:])
                    err_power = m[:,-2:,-2:].diagonal(axis1=1,axis2=2).mean(1)
                    weights.append(dict(seed=int(seed), t=int(t), fold=fold, arm=arm, band=band,
                                        held_Re=sorted(held), coefficients=w.tolist()))
                    for row, cross, power, truth in zip(test.itertuples(), dot, pred_power, err_power):
                        scores.append(dict(seed=seed,t=t,file=row.file,condition=row.condition,origin=row.origin,
                                           fold=fold,band=band,arm=arm,mse=row.mse,error_power=truth,
                                           dot=cross,power=power,gain=2*cross-power))
    return pd.DataFrame(scores), weights


def summarize(d):
    keys = ["seed","t","condition","file","origin","arm"]
    numbers = ["error_power","dot","power","gain"]
    total = d.groupby(keys)[numbers].sum().join(d.groupby(keys).mse.first()).reset_index()
    all_bands = pd.concat([d, total.assign(band="all")], ignore_index=True)
    by = ["seed","t","band","arm"]
    per_re = all_bands.groupby(by+["condition","file"])[["mse"]+numbers].mean().groupby(by+["condition"]).mean()
    macro = per_re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
    out = pd.concat([per_re,macro]).reset_index()
    out["gain_pct"] = 100*out.gain/out.mse
    out["wave_gain_pct"] = 100*out.gain/out.error_power
    out["direction_cosine"] = out["dot"]/np.sqrt(out.power*out.error_power).clip(lower=1e-18)
    return out


if __name__ == "__main__":
    configure("cuda")
    rows, stats = collect()
    scores, fitted = train_and_test(rows, stats)
    path = ROOT/"results"
    scores.to_csv(path/"full_residual_ordered_bands_source.csv.gz", index=False)
    (ROOT/"weights/full_residual_ordered_bands.json").write_text(json.dumps(fitted,separators=(",",":"))+"\n")
    summary = summarize(scores)
    summary.to_csv(path/"full_residual_ordered_bands_summary.csv",index=False)
    print(summary.query('condition=="equal_Re" and band=="all"')[[
        "seed","t","arm","gain_pct","wave_gain_pct","direction_cosine"]].round(5).to_string(index=False))
