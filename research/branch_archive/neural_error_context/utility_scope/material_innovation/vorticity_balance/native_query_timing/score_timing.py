"""Pool seed errors and replay trained controls on the already-scored forcing archive."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, ID
from episode_data import Support
from fit_cylinder_state import predict, restore, verify_clock
from kinematics_data import digest
from physical_metrics import rows
from projected_phase import short_issues
from run_innovations import read_json, write
from run_timing import ARMS, HERE, MODE, alt_bank
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from train_prefix import configure

SEEDS = (42, 7, 109)
FORCING = HERE.parent / "calibrated_transfer"
CACHE = Path(os.environ.get("DIPRED_CALIBRATED_TRANSFER_CACHE", "/tmp/dipred-calibrated-transfer-v1"))


def checked(path, key):
    assert digest(path) == key
    return torch.load(path, map_location="cpu", weights_only=False)


def forcing(controls):
    old = read_json(FORCING / "issue.json")
    truth = read_json(FORCING / "target.json")
    assert old["issued_sha256"] == truth["issued_sha256"] and old["native_denoises"] == 208
    issued = checked(CACHE / old["issued_path"], old["issued_sha256"])
    labels = checked(CACHE / truth["target_path"], truth["target_sha256"])
    columns = [*ID, "group", "dt"]
    idx = pd.DataFrame(issued["rows"])
    assert len(idx) == 52 and idx.file.nunique() == 13
    pd.testing.assert_frame_equal(idx[columns], pd.DataFrame(labels["rows"])[columns])
    y = labels["y"]
    verify_clock(idx, dict(x=issued["x"], y=y))
    idx = idx.assign(panel="used_forcing")
    x = issued["x"].cuda()
    old_fields = issued["prediction"]
    frozen = dict(x=x, native=old_fields["native"].cuda(), **{BASE: old_fields[BASE].cuda()})
    support = Support()
    frozen["hindcast"] = torch.cat([short_issues(b.contiguous(), support) for b in x.split(8)])
    log = []
    within_clock = {}
    for arm in ARMS:
        within_clock[arm], proof = alt_bank(frozen, arm)
        log.append(dict(arm=arm, **proof))
    result = []
    meta = idx[columns].to_dict("records")
    for seed in SEEDS:
        candidates = {
            "aligned": old_fields[f"motion_support__{seed}"],
            "history_query": old_fields[f"motion_history_query__{seed}"],
            "calibrated": old_fields[f"motion_fit_clock__{seed}"],
            "strict_history": old_fields[f"motion_zero_native__{seed}"],
            BASE: old_fields[BASE],
            "native": old_fields["native"],
            "simple_refit": old_fields["simple_refit"],
        }
        for arm in ARMS:
            folder = HERE / "runs" / str(seed) / arm
            model = restore(MODE, 600, folder, {"heads": {MODE: controls[seed]["models"][arm]}})
            candidates[arm] = predict(model, within_clock[arm], idx, MODE).cpu()
        for arm, pred in candidates.items():
            result.extend(dict(r, seed=seed, checkpoint=600) for r in rows(meta, arm, pred, y, old_fields[BASE]))
    return pd.DataFrame(result), pd.DataFrame(log)


def compare(table):
    table = table.assign(first=table.mse.where(table.lead.eq(1)), early5=table.mse.where(table.lead.le(5)),
                         late5=table.mse.where(table.lead.ge(16)))
    pairs = []
    for scope, whole, metrics in (("whole", table, METRICS), ("same_10_targets", shared_clock(table), ("mse",))):
        for (panel, step), frame in whole.groupby(["panel", "checkpoint"]):
            for rate in (0, 1, 2):
                part = frame if rate == 0 else frame.loc[frame.rate.eq(rate)]
                for first, data in ((0, part), *part.groupby("seed")):
                    for m in metrics:
                        score = data.groupby(["group", "file", "arm"])[m].mean().unstack()
                        for other in sorted(set(score)-{"aligned"}):
                            pairs.append(dict(panel=panel, checkpoint=step, rate=rate, seed=first, scope=scope,
                                              metric=m, reference=other, **boot(score[["aligned", other]], gain)))
    return pd.DataFrame(pairs)


def main():
    configure()
    prior = {}
    tables = []
    for seed in SEEDS:
        folder = HERE / "runs" / str(seed)
        stamp = read_json(folder / "receipt.json")
        assert stamp["lock"] == digest(folder / "lock.json")
        assert all(digest(folder / k) == v for k, v in stamp["products"].items())
        prior[seed] = stamp
        tables.append(pd.read_csv(folder / "physical_leads.csv.gz"))
    last, proof = forcing(prior)
    out = HERE / "comparison"
    out.mkdir(exist_ok=True)
    output = pd.concat([*tables, last], ignore_index=True)
    assert not output.duplicated([*ID, "arm", "checkpoint", "seed", "lead"]).any()
    assert output.groupby([*ID, "arm", "checkpoint", "seed"]).lead.nunique().eq(20).all()
    assert np.isfinite(output.mse).all()
    compare(output).to_csv(out / "paired.csv", index=False)
    last.to_csv(out / "forcing_physical_leads.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    proof.to_csv(out / "forcing_query_audit.csv", index=False)
    write(out / "receipt.json", dict(code=digest(Path(__file__)), native_denoises=0,
          prior_issue=digest(FORCING / "issue.json"), prior_target=digest(FORCING / "target.json"),
          seed_runs={str(s): digest(HERE / "runs" / str(s) / "receipt.json") for s in SEEDS},
          products={p.name: digest(p) for p in out.iterdir() if p.name != "receipt.json"},
          independent_confirmation_opened=0))


if __name__ == "__main__":
    main()
