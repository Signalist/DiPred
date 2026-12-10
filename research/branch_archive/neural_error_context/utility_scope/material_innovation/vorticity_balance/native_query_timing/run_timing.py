"""Fit matched motion-state controls above a shared frozen correction."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, HERE as STATE, ID, read
from fit_cylinder_state import OUT as CORE, SNAPSHOTS, normalization, predict, restore, schedule, train_model, verify_clock
from kinematics_data import digest
from motion_query import RESULTS as QUERY, legal_bank
from physical_metrics import rows
from run_innovations import read_json, write
from sampling_context.score_context import METRICS, boot, gain
from score_innovations import shared_clock
from sequence_model import low, synthesize
from train_prefix import configure

HERE = Path(__file__).resolve().parent
MODE = "motion_support"
ARMS = ("reversed", "first_direction")


def alt_bank(data, arm):
    delta = low(data["native"] - data[BASE])
    size = delta.square().mean((1, 3, 4), keepdim=True).sqrt()
    if arm == "reversed":
        wrong = delta.flip(2)
    else:
        assert arm == "first_direction"
        wrong = delta[:, :, :1].expand_as(delta)
    wrong_size = wrong.square().mean((1, 3, 4), keepdim=True).sqrt()
    assert torch.all(wrong_size > 1e-10)
    proposal = data[BASE] + synthesize(wrong*(size/wrong_size))
    projected = low(proposal - data[BASE])
    calc = projected.square().mean((1, 3, 4), keepdim=True).sqrt()
    torch.testing.assert_close(calc, size, atol=2e-7, rtol=2e-5)
    return dict(data, native=proposal), dict(
        max_rms_delta=float((calc-size).abs().max()), aligned_lag1=float(delta.diff(dim=2).square().mean()),
        alternative_lag1=float(projected.diff(dim=2).square().mean()))


def comparators(raw):
    raw = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                     late5=raw.mse.where(raw.lead.ge(16)))
    stats = []
    for scope, panel, metrics in (("whole", raw, METRICS), ("same_10_targets", shared_clock(raw), ("mse",))):
        for (name, rate, step), f in panel.groupby(["panel", "rate", "checkpoint"]):
            for m in metrics:
                scores = f.groupby(["group", "file", "arm"])[m].mean().unstack()
                for arm in (*ARMS, "history_query", BASE, "original_weights_reversed"):
                    stats.append(dict(panel=name, rate=rate, checkpoint=step, scope=scope, metric=m, reference=arm,
                                      **boot(scores[["aligned", arm]], gain)))
    return pd.DataFrame(stats)


def run(seed):
    configure()
    output = HERE / "runs" / str(seed)
    output.mkdir(exist_ok=True, parents=True)
    lock = output / "lock.json"
    spec = dict(code=digest(Path(__file__)), protocol=digest(HERE / "PROTOCOL.md"),
                source=digest(STATE / "data_receipt.json"), native_model=digest(CORE / str(seed) / "receipt.json"),
                original_history_query=digest(QUERY / "receipt.json"), seed=seed, checkpoints=list(SNAPSHOTS),
                independent_confirmation_opened=0, new_native_denoises=0)
    if lock.exists():
        assert read_json(lock) == spec
    else:
        write(lock, spec)
    panels = read()
    tag, train, index = next(panels)
    assert tag == "fit" and len(train["x"]) == 224 and index.file.nunique() == 28
    _, fixed = normalization(train, index)
    order = schedule(index, seed, SNAPSHOTS[-1])
    pd.DataFrame(order).to_csv(output / "draws.csv", index=False)
    models, checks = {}, []
    for arm in ARMS:
        altered, proof = alt_bank(train, arm)
        checks.append(dict(split=tag, arm=arm, **proof))
        path = output / arm
        path.mkdir(exist_ok=True)
        receipt = path / "training.json"
        if receipt.exists():
            models[arm] = read_json(receipt)
        else:
            models[arm] = train_model(altered, index, MODE, order, seed, fixed, path)
            write(receipt, models[arm])
        del altered
    del train
    control = read_json(QUERY / "receipt.json")["models"]["motion_history_query"][str(seed)]
    native = read_json(CORE / str(seed) / "receipt.json")
    assert {native["heads"][MODE]["params"], control["params"], *(x["params"] for x in models.values())} == {
        models[ARMS[0]]["params"]}
    results = []
    for tag, bank, idx in panels:
        verify_clock(idx, bank)
        alt = {}
        for arm in ARMS:
            alt[arm], proof = alt_bank(bank, arm)
            checks.append(dict(split=tag, arm=arm, **proof))
        meta = idx[[*ID, "group", "dt"]].to_dict("records")
        for step in SNAPSHOTS:
            aligned = restore(MODE, step, CORE / str(seed), native)
            historical = restore(MODE, step, QUERY / "motion_history_query" / str(seed), {"heads": {MODE: control}})
            refit = {arm: restore(MODE, step, output / arm, {"heads": {MODE: models[arm]}}) for arm in ARMS}
            candidates = {
                BASE: bank[BASE],
                "aligned": predict(aligned, bank, idx, MODE),
                "history_query": predict(historical, legal_bank(bank, idx, "motion_history_query"), idx, MODE),
                "original_weights_reversed": predict(aligned, alt["reversed"], idx, MODE),
            }
            candidates.update({arm: predict(model, alt[arm], idx, MODE) for arm, model in refit.items()})
            for arm, field in candidates.items():
                results.extend(dict(m, checkpoint=step, seed=seed) for m in rows(meta, arm, field, bank["y"], bank[BASE]))
        print(tag, len(idx), "archival windows scored", flush=True)
    raw = pd.DataFrame(results)
    key = [*ID, "arm", "checkpoint"]
    assert not raw.duplicated([*key, "lead"]).any()
    assert raw.groupby(key).lead.nunique().eq(20).all()
    raw.to_csv(output / "physical_leads.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    comparators(raw).to_csv(output / "paired.csv", index=False)
    pd.DataFrame(checks).to_csv(output / "matched_query.csv", index=False)
    products = ["matched_query.csv", "paired.csv", "physical_leads.csv.gz", "draws.csv"]
    write(output / "receipt.json", dict(lock=digest(lock), models=models, products={k: digest(output/k) for k in products},
                                        new_native_denoises=0, independent_confirmation_opened=0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=(42, 7, 109), default=42)
    run(p.parse_args().seed)
