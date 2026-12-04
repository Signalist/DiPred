"""Twenty observed frames to 200 unobserved frames with one- or twenty-frame feedback."""
import h5py
import numpy as np
import pandas as pd
import torch
from .data import ARMS, CACHE, OUT, RAW, configure, digest, field, loadjson, predictor, rows
from .linear import FOLDER, LinearHead

HORIZON = 200
ORIGINS = (40, 240, 440)

@torch.inference_mode()
def forecast(history, net, head, stride, horizon=HORIZON):
    """Only the initial observations enter this function. Each branch owns its history."""
    if stride not in (1, 20) or horizon % stride:
        raise ValueError("Stride must divide the horizon")
    h_raw, h_corrected = history.clone(), history.clone()
    zero = torch.zeros_like(history)[:, None]
    mask = torch.zeros((len(history), 1), dtype=torch.bool, device=history.device)
    outputs = {name: [] for name in ("raw", "output_only", "feedback")}
    for _ in range(horizon // stride):
        raw, on_feedback = net(torch.cat([h_raw, h_corrected])).chunk(2)
        plain = raw + head(h_raw, raw, zero, mask)
        corrected = on_feedback + head(h_corrected, on_feedback, zero, mask)
        for name, prediction in zip(outputs, (raw, plain, corrected)):
            outputs[name].append(prediction[:, :, :stride].clone())
        h_raw = torch.cat([h_raw[:, :, stride:], raw[:, :, :stride]], dim=2)
        h_corrected = torch.cat([h_corrected[:, :, stride:], corrected[:, :, :stride]], dim=2)
    return {name: torch.cat(parts, dim=2) for name, parts in outputs.items()}

def observed(file, origin):
    with h5py.File(RAW / file) as src:
        return field(src, origin)

def panel(back, role):
    path = OUT / f"rollout-{role}-{back}.csv.gz"
    if path.exists():
        return
    weight = FOLDER / f"{back}-spatial_none-0-ridge.pt"
    assert digest(weight) == loadjson(OUT / "spatial-lock.json")[weight.name]
    head = LinearHead(torch.load(weight)).cuda().eval()
    net = predictor(back)
    archive = CACHE / "rollout" / role / back
    archive.mkdir(parents=True, exist_ok=True)
    records, receipts = [], []
    for origin in ORIGINS:
        files = [r["file"] for r in rows(role)]
        for start in range(0, len(files), 6):
            group = files[start:start+6]
            initial = torch.stack([observed(f, origin) for f in group]).cuda()
            for stride in (20, 1):
                issued = forecast(initial, net, head, stride)
                for i, file in enumerate(group):
                    target_path = archive / f"{file}-{origin}-{stride}.npy"
                    values = np.stack([v[i].cpu().numpy() for v in issued.values()])
                    np.save(target_path, values)
                    receipts.append(dict(file=file, origin=origin, stride=stride, sha256=digest(target_path)))
                    # This trajectory's entire forecast is immutable before its target is accessed.
                    truth = torch.cat([observed(file, origin+j) for j in range(20, 201, 20)], dim=1).numpy()
                    values = values.astype(np.float64)
                    error = np.square(values-truth).mean(axis=(-2,-1))
                    limit = 100 * float(initial[i].abs().max())
                    bad = (~np.isfinite(values) | (np.abs(values)>limit)).any(axis=(-1,-2))
                    for a, name in enumerate(issued):
                        for c, chan in enumerate(("u","v")):
                            records.append(pd.DataFrame(dict(file=file, origin=origin, stride=stride, method=name,
                                channel=chan, lead=np.arange(1,HORIZON+1), mse=error[a,c], failed=bad[a,c])))
        print("rollout", role, back, origin, flush=True)
    pd.DataFrame(receipts).to_csv(OUT / f"rollout-receipts-{role}-{back}.csv", index=False)
    tmp = path.with_suffix(".tmp")
    pd.concat(records, ignore_index=True).to_csv(tmp, index=False, compression="gzip")
    tmp.replace(path)

def summarize():
    import matplotlib.pyplot as plt
    panels = [pd.read_csv(OUT / f"rollout-{role}-{back}.csv.gz").assign(role=role, back=back)
              for role in ("dev", "test") for back in ARMS]
    frame = pd.concat(panels, ignore_index=True)
    assert not frame.mse.isna().any(), "A nonfinite trajectory requires explicit failure reporting"
    frame["block"] = (frame.lead-1)//20+1
    keys = ["role","back","stride","method"]
    files = frame.groupby(keys+["file","block"]).agg(mse=("mse","mean"), failed=("failed","sum")).reset_index()
    files.to_csv(OUT / "rollout-files.csv.gz",index=False)
    total = files.groupby(keys).agg(mse=("mse","mean"), failed=("failed","sum")).reset_index()
    blocks = files.groupby(keys+["block"]).agg(mse=("mse","mean"), failed=("failed","sum")).reset_index()
    for df, indexes, name in [(total, keys, "rollout-matrix"), (blocks, keys+["block"], "rollout-blocks")]:
        on = [i for i in indexes if i!="method"]
        for ref in ("raw","output_only"):
            baseline = df[df.method==ref][on+["mse"]].rename(columns={"mse":"baseline"})
            df = df.merge(baseline, on=on, validate="many_to_one")
            df["gain_vs_"+ref] = 100*(1-df.mse/df.baseline)
            df = df.drop(columns="baseline")
        df.to_csv(OUT / (name+".csv"), index=False)
    fig, axes = plt.subplots(2,3,figsize=(12,6),constrained_layout=True)
    for col, back in enumerate(ARMS[:3]):
        for row, stride in enumerate((20,1)):
            ax = axes[row,col]
            for method, group in blocks.query("role=='test' and back==@back and stride==@stride").groupby("method"):
                ax.plot(group.block*20, group.mse*1e6, marker=".", label=method)
            ax.set_title(f"{back}, stride {stride}"); ax.set_yscale("log")
            ax.set_xlabel("End lead of 20-frame block")
    axes[0,0].legend(); axes[0,0].set_ylabel("Test MSE × 1e6"); axes[1,0].set_ylabel("Test MSE × 1e6")
    fig.savefig(OUT/"rollout.png",dpi=145);plt.close(fig)

if __name__=="__main__":
    configure()
    for back in ARMS:
        for role in ("dev","test"):
            panel(back, role)
    summarize()
