"""Attribute held-out PIV score differences using frozen predictions in m/s."""
import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from external_ridge import OUT, POINT_ISSUE, RELEASE, SEEDS, base_paths, extra_path
from issue_external import ISSUE, validate_issue
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import METRICS, TARGET, weighted_square


PAIRS = (
    ("ridge_with_native", "ordinary_ridge"),
    ("ridge_without_native", "ordinary_ridge"),
    ("ridge_with_native", "ridge_without_native"),
    ("history_with_native", "history_without_native"),
    ("history_without_native", "strong_state_history"),
)


def window_square(field, mask):
    per_lead = (field.square() * mask).sum((1, 3, 4)) / (2 * mask.sum((1, 3, 4)))
    return per_lead.mean(1)


def decompose(error, delta, square, mask):
    before = square(error, mask)
    energy = square(delta, mask)
    after = square(error - delta, mask)
    # Polarization with the same area and time weights as the reported MSE.
    alignment = 4 * square((error + delta) / 2, mask) - before - energy
    torch.testing.assert_close(before - after, alignment - energy, rtol=0, atol=1e-12)
    return torch.stack((before, after, alignment, energy, before - after), dim=1)


def main():
    torch.set_num_threads(4)
    archive, labels = base_paths()
    issue = validate_issue(archive)
    target, sidecar = read_json(TARGET), read_json(POINT_ISSUE)
    scored = read_json(OUT / "receipt.json")
    assert target["issue"] == sidecar["upstream_issue"] == sha_file(ISSUE)
    assert scored["truth"] == sha_file(TARGET) and scored["forecast"] == sha_file(POINT_ISSUE)
    assert target["labels"] == sha_file(labels) and sidecar["tensor"] == sha_file(extra_path())
    assert sidecar["weights"] == sha_file(RELEASE)
    original = torch.load(archive, map_location="cpu", weights_only=False)
    candidate = torch.load(extra_path(), map_location="cpu", weights_only=False)
    outcome = torch.load(labels, map_location="cpu", weights_only=True)
    assert original["rows"] == candidate["rows"] and issue["windows"] == len(candidate["rows"])
    data = pd.read_csv(OUT / "physical_leads.csv.gz")
    measures = [*METRICS, "fluctuation", "target_fluctuation", "fluct_corr", "area"]
    files = data.groupby(["group", "file", "arm", "seed"])[measures].mean().reset_index()
    folder = OUT.parent / "poitiers_attribution"
    folder.mkdir(exist_ok=True)
    files.to_csv(folder / "files.csv", index=False)
    pooled = files.groupby(["group", "file", "arm"]).mse.mean().unstack("arm")
    refs = ("native", "simple_refit", "strong_direct")
    comparisons = []
    for arm in ("ridge_with_native", "ridge_without_native", "history_without_native"):
        for reference in refs:
            pair = pooled[[arm, reference]]
            comparisons.append(dict(arm=arm, reference=reference,
                                    files_improved=int(pair[arm].lt(pair[reference]).sum()), **boot(pair, gain)))
    pd.DataFrame(comparisons).to_csv(folder / "reference_pairs.csv", index=False)
    score_by_window = data.groupby(["file", "origin", "arm", "seed"])[["mse", "dynamic"]].mean()
    mask = outcome["mask"][:, None]
    persistent = mask.all(2, keepdim=True).expand(-1, -1, mask.shape[2], -1, -1)
    y = outcome["y"].double()
    terms = ("reference_mse", "candidate_mse", "twice_alignment", "energy", "net_gain")
    result = []
    for seed in SEEDS:
        predictions = {**original["shared"], **candidate["pred"][seed]}
        for arm, reference in PAIRS:
            base = predictions[reference].double()
            error, delta = y - base, predictions[arm].double() - base
            both = {
                "mse": decompose(error, delta, window_square, mask),
                "dynamic": decompose(error - error.mean(2, keepdim=True),
                                     delta - delta.mean(2, keepdim=True), weighted_square, persistent),
            }
            for field, values in both.items():
                for row, vector in zip(candidate["rows"], values.tolist()):
                    observed = [score_by_window.loc[(row["file"], row["origin"], name, seed), field]
                                for name in (reference, arm)]
                    np.testing.assert_allclose(vector[:2], observed, atol=2e-10, rtol=2e-5)
                    result.append(dict(file=row["file"], group=row["group"], origin=row["origin"],
                                       seed=seed, field=field, arm=arm, reference=reference,
                                       **dict(zip(terms, vector))))
    table = pd.DataFrame(result)
    table.to_csv(folder / "direction_windows.csv", index=False)
    key = ["group", "file", "field", "arm", "reference"]
    table.groupby(key)[list(terms)].mean().reset_index().to_csv(folder / "direction_files.csv", index=False)
    write(folder / "receipt.json", dict(code=sha_file(__file__), predictions=sha_file(POINT_ISSUE),
          target=sha_file(TARGET), score=sha_file(OUT / "receipt.json"), records=len(table),
          products={p.name: sha_file(p) for p in folder.glob("*.csv")}))


if __name__ == "__main__":
    main()
