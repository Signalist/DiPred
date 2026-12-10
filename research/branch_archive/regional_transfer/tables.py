"""Render registered scores without choosing tasks or dropping cohorts."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data import OUT, HERE, ROLES
from queries import NAMES


def md(frame, digits=3):
    a = frame.copy().reset_index()

    def val(x):
        if isinstance(x, (np.floating, float)):
            return f"{x:.{digits}f}" if np.isfinite(x) else "—"
        return str(x)

    return "\n".join(
        [
            "| " + " | ".join(map(str, a.columns)) + " |",
            "|" + "|".join(["---"] * len(a.columns)) + "|",
        ]
        + ["| " + " | ".join(map(val, row)) + " |" for row in a.to_numpy()]
    )


def main():
    d = pd.read_csv(OUT / "scores.csv.gz")
    a = d[(d.members == 0) & d.split.isin(ROLES)]
    sections = [
        "# 已登记区域评分",
        "列顺序为源验证、旧开发、历史及追加两工况。CRPS 乘以 1000，覆盖与两尾以百分数计。每个窗口的均值、三个分位与三个 pinball 均随原始评分归档。",
    ]
    for ch in ["u", "v"]:
        sections.append(f"## {ch} 分量各任务的绝对 CRPS")
        for arm in [
            "M3_independent",
            "M3_separable",
            "M3_joint",
            "M3_shared",
            "M3_task",
            "M3_six",
            "M3_loo",
        ]:
            v = a[(a.arm == arm) & (a.channel == ch)].pivot(
                index="query", columns="split", values="crps"
            )
            sections.extend(
                [
                    f"### {arm}",
                    md(
                        v.reindex([q for q in NAMES if q in v.index] + ["six_means"])[
                            list(ROLES)
                        ]
                        * 1000
                    ),
                ]
            )
        sections.append(f"## {ch} 分量可分离模型的覆盖、漏下尾和漏上尾")
        v = a[(a.arm == "M3_separable") & (a.channel == ch)]
        for role in ROLES:
            q = (
                v[v.split == role]
                .set_index("query")
                .loc[
                    NAMES + ["six_means"],
                    ["cover", "lower", "upper", "width", "pin05", "pin50", "pin95"],
                ]
            )
            q[["cover", "lower", "upper"]] *= 100
            q[["width", "pin05", "pin50", "pin95"]] *= 1000
            sections.extend([f"### {role}（宽度、pinball ×1000）", md(q)])
    (HERE / "TASKS.md").write_text("\n\n".join(sections) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True)
    xy = np.arange(len(ROLES))
    for i, (arm, label) in enumerate(
        [
            ("M3_independent", "Independent"),
            ("M3_separable", "Separable"),
            ("M3_joint", "Paired factors"),
            ("M3_six", "Direct 6-D"),
        ]
    ):
        z = (
            a[(a.channel == "u") & (a["query"] == "six_means") & (a.arm == arm)]
            .set_index("split")
            .loc[list(ROLES)]
        )
        axes[0].plot(xy, z.crps * 1000, "o-", label=label, lw=1.2)
    axes[0].set_xticks(xy)
    axes[0].set_xticklabels(
        ["Source", "Development", "Historical", "Additional"], rotation=15
    )
    axes[0].legend(fontsize=8)
    axes[0].set_ylabel("Six-mean CRPS × 1000")
    f = (
        a[(a.arm == "M3_separable") & (a.channel == "u") & (a.split == "historical")]
        .set_index("query")
        .loc[NAMES[:6] + NAMES[8:]]
    )
    x = np.arange(len(f))
    axes[1].bar(x - 0.19, f.lower * 100, 0.38, label="Below q05")
    axes[1].bar(x + 0.19, f.upper * 100, 0.38, label="Above q95")
    axes[1].axhline(5, color="black", ls="--", lw=0.8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(f.index, rotation=45, ha="right")
    axes[1].set_ylabel("Historical misses (%)")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT / "regional-scores.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
