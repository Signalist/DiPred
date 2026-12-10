"""Refit a direction control preserving all temporal inner products of the query."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from cylinder_data import BASE, HERE as STATE, ID, read
from episode_data import Support
from fit_cylinder_state import OUT as CORE, SNAPSHOTS, normalization, predict, restore, schedule, train_model, verify_clock
from kinematics_data import digest
from physical_metrics import rows
from projected_phase import short_issues
from run_innovations import read_json, write
from run_timing import HERE, MODE
from score_timing import CACHE, FORCING, SEEDS, checked, compare
from sequence_model import low, synthesize
from train_prefix import configure

OUT = HERE / "reflection"


def reflect(bank):
    detail = low(bank["native"]-bank[BASE])
    matrix = detail.transpose(1, 2).flatten(2).double()
    mean = matrix.mean(1, keepdim=True)
    axis = mean/mean.norm(dim=-1, keepdim=True).clamp_min(1e-16)
    assert torch.allclose(axis.norm(dim=-1), torch.ones_like(axis[..., 0]), atol=1e-8, rtol=0)
    parallel = (matrix * axis).sum(dim=-1, keepdim=True)*axis
    changed = (2*parallel-matrix).float().reshape_as(detail.transpose(1, 2)).transpose(1, 2)
    alternative = bank[BASE]+synthesize(changed)
    replay = low(alternative-bank[BASE]).transpose(1, 2).flatten(2).double()
    gram = matrix @ matrix.transpose(1, 2)
    gram_alt = replay @ replay.transpose(1, 2)
    torch.testing.assert_close(gram_alt, gram, atol=5e-7, rtol=1e-5)
    torch.testing.assert_close(replay.mean(1), mean[:, 0], atol=1e-7, rtol=1e-6)
    return dict(bank, native=alternative), dict(
        max_temporal_gram_delta=float((gram_alt-gram).abs().max()),
        max_average_field_delta=float((replay.mean(1)-mean[:, 0]).abs().max()),
        mean_orthogonal_fraction=float((matrix-parallel).square().sum((1, 2)).div(matrix.square().sum((1, 2))).mean()),
    )


def measurement(index, predictions, truth, base, seed, step):
    meta = index[[*ID, "group", "dt"]].to_dict("records")
    return [dict(v, seed=seed, checkpoint=step) for arm, pred in predictions.items()
            for v in rows(meta, arm, pred, truth, base)]


def source():
    panels = read()
    name, fit, index = next(panels)
    assert name == "fit" and len(index) == 224 and index.file.nunique() == 28
    other, proof = reflect(fit)
    accuracy = [dict(panel=name, **proof)]
    _, fixed = normalization(fit, index)
    locks = {}
    for seed in SEEDS:
        folder = OUT / str(seed)
        folder.mkdir(exist_ok=True, parents=True)
        path = folder / "training.json"
        order = schedule(index, seed, SNAPSHOTS[-1])
        stored_draws = HERE / "runs" / str(seed) / "draws.csv"
        np.testing.assert_array_equal(np.stack(order), pd.read_csv(stored_draws).to_numpy())
        spec = dict(code=digest(Path(__file__)), definition=digest(HERE / "REFLECTION.md"),
                    archive=digest(STATE / "data_receipt.json"), draws=digest(stored_draws), seed=seed)
        if path.exists():
            receipt = read_json(path)
            assert receipt["specification"] == spec
        else:
            trained = train_model(other, index, MODE, order, seed, fixed, folder)
            receipt = dict(specification=spec, head=trained)
            write(path, receipt)
        locks[seed] = receipt["head"]
    del fit, other
    records = []
    for name, bank, index in panels:
        verify_clock(index, bank)
        other, proof = reflect(bank)
        accuracy.append(dict(panel=name, **proof))
        for seed in SEEDS:
            original = read_json(CORE / str(seed) / "receipt.json")
            assert original["heads"][MODE]["params"] == locks[seed]["params"]
            for step in SNAPSHOTS:
                ordered = restore(MODE, step, CORE / str(seed), original)
                counter = restore(MODE, step, OUT / str(seed), {"heads": {MODE: locks[seed]}})
                fields = dict(aligned=predict(ordered, bank, index, MODE), reflected=predict(counter, other, index, MODE))
                records.extend(measurement(index, fields, bank["y"], bank[BASE], seed, step))
    return records, accuracy, locks


def forcing(locks):
    old = read_json(FORCING / "issue.json")
    real = read_json(FORCING / "target.json")
    assert old["issued_sha256"] == real["issued_sha256"]
    cache = checked(CACHE / old["issued_path"], old["issued_sha256"])
    target = checked(CACHE / real["target_path"], real["target_sha256"])
    index = pd.DataFrame(cache["rows"])
    pd.testing.assert_frame_equal(index[list(ID)], pd.DataFrame(target["rows"])[list(ID)])
    assert len(index) == 52 and index.file.nunique() == 13
    y = target["y"]
    verify_clock(index, dict(x=cache["x"], y=y))
    x = cache["x"].cuda()
    bank = cache["prediction"]
    support = Support()
    known = dict(x=x, native=bank["native"].cuda(), **{BASE: bank[BASE].cuda()},
                 hindcast=torch.cat([short_issues(xi.contiguous(), support) for xi in x.split(8)]))
    other, proof = reflect(known)
    result = []
    for seed in SEEDS:
        state = restore(MODE, 600, OUT / str(seed), {"heads": {MODE: locks[seed]}})
        pred = dict(aligned=bank[f"motion_support__{seed}"], reflected=predict(state, other, index, MODE).cpu())
        result.extend(measurement(index.assign(panel="used_forcing"), pred, y, bank[BASE], seed, 600))
    return result, dict(panel="used_forcing", **proof)


def main():
    configure()
    data, audits, locks = source()
    more, proof = forcing(locks)
    leads = pd.DataFrame([*data, *more])
    key = [*ID, "arm", "checkpoint", "seed"]
    assert not leads.duplicated([*key, "lead"]).any()
    assert leads.groupby(key).lead.nunique().eq(20).all()
    leads.to_csv(OUT / "physical_leads.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    compare(leads).to_csv(OUT / "paired.csv", index=False)
    pd.DataFrame([*audits, proof]).to_csv(OUT / "query_audit.csv", index=False)
    files = ("physical_leads.csv.gz", "paired.csv", "query_audit.csv", *(f"{s}/training.json" for s in SEEDS))
    write(OUT / "receipt.json", dict(code=digest(Path(__file__)), archived_truth=digest(FORCING / "target.json"),
          original_fit_data=digest(STATE / "data_receipt.json"), products={k: digest(OUT/k) for k in files},
          independent_confirmation_opened=0, new_native_denoises=0))


if __name__ == "__main__":
    main()
