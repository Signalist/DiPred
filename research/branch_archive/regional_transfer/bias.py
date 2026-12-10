"""Post-release descriptive moments. No evaluation-derived adjustment is issued or scored."""

import numpy as np
import pandas as pd
from data import OUT, ROLES
from queries import NAMES

stats = []
for role in ("inside", "calibration", *ROLES):
    frame = pd.read_csv(OUT / f"gaussian-{role}.csv.gz")
    selected = frame[
        frame.arm.isin(
            [
                "M0_sep",
                "M1_translation",
                "base_scale_held",
                "M3_separable",
                "M3_joint",
                "M3_six",
            ]
        )
    ]
    for (arm, re, c, q), g in selected.groupby(["arm", "re", "channel", "query"]):
        groups = g.groupby("file")
        z = groups.z.mean().to_numpy()
        total = groups.z.apply(lambda x: (x * x).mean()).mean()
        # Cross-file product estimates a shared signed offset without fitting an intercept on these files.
        cross = (z.sum() ** 2 - z @ z) / (len(z) * (len(z) - 1))
        stats.append(
            dict(
                split=role,
                arm=arm,
                re=re,
                channel=c,
                query=q,
                files=len(z),
                z_mean=z.mean(),
                z_rms=np.sqrt(total),
                shared_offset_cross=cross,
                residual_second=total - cross,
                negative_files=int((z < 0).sum()),
                lower=groups.lower.mean().mean(),
                upper=groups.upper.mean().mean(),
            )
        )
d = pd.DataFrame(stats)
d.to_csv(OUT / "bias-by-condition.csv", index=False)
q = (
    d[(d.arm == "M3_separable") & (d.channel == "u") & d["query"].isin(NAMES[:6])]
    .groupby(["split", "re"])
    .mean(numeric_only=True)
)
print(
    q[["z_mean", "z_rms", "shared_offset_cross", "residual_second", "lower", "upper"]]
    .round(3)
    .to_string()
)
