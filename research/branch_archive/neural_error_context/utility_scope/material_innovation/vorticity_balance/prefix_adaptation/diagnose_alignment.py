"""Offline factorial diagnosis of shadow-prefix shift and objective shift."""

import pandas as pd
import torch

from issue_prefix_adapt import restore
from kinematics_data import digest
from run_innovations import write
from sequence_model import UNIT, low
from prefix_model import apply_update, query_parts, target_suffix, updates
from train_prefix import COMPRESS, HERE, OUT, Panel, configure


@torch.no_grad()
def inspect_panel(panel, prefix):
    real = low(panel.truth)
    base = low(panel.reference)
    x = low(panel.x)
    batches = []
    for i in range(0, len(x), 8):
        xi, yi, vi, rate = (v[i:i+8] for v in (x, real, base, panel.rates))
        issued, basis = prefix.issue(xi, rate)
        error = (target_suffix(xi) - issued) / UNIT
        proposals = updates(basis, error)
        for tag, track in (("issued_prefix", vi), ("true_prefix_diagnostic", yi)):
            for lag in (1, 4):
                p, b = query_parts(prefix, xi, track, rate, lag)
                for k, coeff in proposals.items():
                    delta = apply_update(b, coeff) * UNIT
                    # Both rows use the same target. The anchor varies from the
                    # proxy forecaster to the frozen 20-step deployment point.
                    for objective, anchor in (("proxy", p), ("frozen", vi.transpose(1, 2))):
                        res = yi.transpose(1, 2) - anchor
                        energy = delta.square().mean((2, 3, 4))
                        dot = (delta * res).mean((2, 3, 4))
                        before = res.square().mean((2, 3, 4))
                        after = before + energy - 2*dot
                        safe = (energy * before).clamp_min(1e-24).sqrt()
                        packed = torch.stack((before, after, dot/safe, energy, dot), 2).cpu().numpy()
                        for lead in range(20):
                            keys = [v for v in ("group", "file", "rate", "origin", "boundary", "member")]
                            batches.append(panel.idx.iloc[i:i+len(xi)][keys].assign(
                                panel=panel.name, issue=tag, objective=objective, arm=k, lag=lag, lead=lead+1,
                                before=packed[:, lead, 0], after=packed[:, lead, 1], cosine=packed[:, lead, 2],
                                energy=packed[:, lead, 3], dot=packed[:, lead, 4]))
    return pd.concat(batches, ignore_index=True)


def main():
    configure()
    seed = 42
    prefix, _ = restore(seed, ())
    reports = []
    for name in ("source_held", "registered_replay"):
        panel = Panel(name, seed)
        panel.prepare(prefix, seed)
        panel.target()
        reports.append(inspect_panel(panel, prefix))
    raw = HERE / "results" / "alignment_factorial.csv.gz"
    data = pd.concat(reports, ignore_index=True)
    data.to_csv(raw, index=False, compression=COMPRESS)
    axes = ["panel", "issue", "objective", "lag", "arm"]
    values = ["before", "after", "cosine", "energy", "dot"]
    detail = data.assign(segment=pd.cut(data.lead, [0, 5, 15, 20], labels=["1–5", "6–15", "16–20"]))
    tables = []
    for scope, v in (("whole", data), ("segment", detail)):
        levels = [*axes, "segment"] if scope == "segment" else axes
        means = v.groupby([*levels, "file"], observed=True)[values].mean()
        means = means.groupby(level=levels, observed=True).mean().reset_index()
        means["gain"] = 100 * (1 - means.after / means.before)
        tables.append(means.assign(scope=scope))
    summary = raw.with_name("alignment_factorial_summary.csv")
    pd.concat(tables, ignore_index=True).to_csv(summary, index=False)
    write(raw.with_name("alignment_factorial_receipt.json"), dict(
        code=digest(HERE/"diagnose_alignment.py"), freeze=digest(OUT/"42/freeze.json"),
        raw=digest(raw), summary=digest(summary), rows=len(data),
        uses_future_true_prefix_for_offline_diagnostic=True,
        new_native_denoises=0, independent_confirmation_opened=0))


if __name__ == "__main__":
    main()
