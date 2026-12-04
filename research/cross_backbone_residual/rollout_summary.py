"""Whole-trajectory intervals and physical error curves for the 200-frame task."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .data import OUT, PRIMARY

def main():
    files = pd.read_csv(OUT / "rollout-trained-files.csv")
    direct = pd.concat([
        pd.read_csv(OUT / f"rollout-direct-{role}.csv.gz").assign(role=role)
        for role in ("dev", "test")
    ])
    direct["block"] = (direct.lead - 1) // 20 + 1
    pairs = []
    rng = np.random.default_rng(2419)
    for (back, role), group in files.groupby(["back", "role"]):
        errors = group.pivot(index="file", columns="method", values="mse")
        errors["direct200"] = direct[direct.role == role].groupby("file").mse.mean()
        assert errors.notna().all().all()
        samples = rng.integers(len(errors), size=(5000, len(errors)))
        for method, ref in [("feedback", "raw"), ("output_only", "raw"),
                            ("feedback", "output_only"), ("feedback", "direct200")]:
            value = errors[method].to_numpy()
            base = errors[ref].to_numpy()
            gains = 100 * (1 - value[samples].mean(1) / base[samples].mean(1))
            low, high = np.quantile(gains, [.025, .975])
            pairs.append(dict(back=back, role=role, method=method, reference=ref,
                              gain=100*(1-value.mean()/base.mean()), lo=low, hi=high,
                              wins=int((value < base).sum()), files=len(value)))
    pd.DataFrame(pairs).to_csv(OUT / "rollout-trained-paired.csv", index=False)

    transferred = pd.read_csv(OUT / "rollout-blocks.csv").query("stride == 20")
    trained = pd.read_csv(OUT / "rollout-trained-blocks.csv")
    direct_curve = direct.query("role == 'test'").groupby("block").mse.mean()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), constrained_layout=True)
    for ax, back in zip(axes, PRIMARY):
        ax.plot(20*direct_curve.index, direct_curve*1e6, "--", label="direct 20 to 200")
        for source, mode, label in [(transferred, "raw", "raw"),
                                    (transferred, "feedback", "20-frame fit, feedback"),
                                    (trained, "output_only", "rollout fit, output only"),
                                    (trained, "feedback", "rollout fit, feedback")]:
            v = source.query("role=='test' and back==@back and method==@mode")
            ax.plot(v.block*20, v.mse*1e6, marker=".", label=label)
        ax.set_title(back)
        ax.set_xlabel("End lead of 20-frame block")
    axes[0].set_ylabel("Test MSE × 1e6")
    axes[0].legend(fontsize=7)
    fig.savefig(OUT / "rollout-training.png", dpi=145)
    plt.close(fig)

if __name__ == "__main__":
    main()
