"""Isolate first-lead signed alignment and compare frozen heads at equal patch energy."""

import json
from pathlib import Path

import pandas as pd
import torch

from analyze_alignment import paired
from band_basis import norm, tile, untile
from capture_early import HERE, load
from early_model import ARMS, midpoint
from fit_early import OUT, STEPS, prediction, restore
from fit_material import set_device
from kinematics_data import digest
from physical_metrics import rows

DIAG = HERE / "energy"


@torch.inference_mode()
def main():
    set_device()
    DIAG.mkdir(exist_ok=True)
    root = OUT / "42"
    ledger = json.loads((root / "receipt.json").read_text())
    _, (bank, table, _) = load()
    meta = table.to_dict("records")
    center = midpoint(bank)
    residual = bank["y"] - center
    delta = {k: prediction(restore(root, k, STEPS[-1], ledger), bank, k) - center for k in ARMS}
    patches = {k: tile(d) for k, d in delta.items()}
    available = torch.stack([norm(u) for u in patches.values()]).amin(0)
    floor = available > 1e-10
    reference = "midpoint"
    matched = rows(meta, reference, center, bank["y"], center)
    accounting = []
    worst = 0.
    for arm, d in delta.items():
        d2 = d.square().mean((1, 3, 4))
        align = (d*residual).mean((1, 3, 4))
        predict_mse = (d-residual).square().mean((1, 3, 4))
        base_mse = residual.square().mean((1, 3, 4))
        assert (predict_mse-base_mse-(d2-2*align)).abs().max() < 3e-10
        for m, values in zip(meta, torch.stack((base_mse, predict_mse, d2, align), dim=2).cpu().tolist()):
            for lead, (base, actual, energy, signed) in enumerate(values, 1):
                accounting.append(dict(m, arm=arm, lead=lead, base_mse=base, mse=actual,
                                       update_energy=energy, signed_alignment=signed, mse_change=actual-base))
        u = patches[arm]
        matched_patches = u * (available*floor) / norm(u).clamp_min(1e-10)
        wrong = (norm(matched_patches) - available*floor).abs().max().item()
        worst = max(worst, wrong)
        yhat = center + untile(matched_patches, center)
        matched.extend(rows(meta, arm, yhat, bank["y"], center))

    result = pd.DataFrame(accounting)
    assert len(result) == 60 * 6 * 20 and worst < 2e-6
    result.to_csv(DIAG / "energy_leads.csv.gz", index=False)
    m = pd.DataFrame(matched)
    m.to_csv(DIAG / "matched_physical_leads.csv.gz", index=False)
    assert len(m) == 60 * 7 * 20
    bounds = []
    for stage, mask in (("whole", m.lead.ge(1)), ("first", m.lead.eq(1)), ("late5", m.lead.ge(16))):
        subset = m[mask]
        for ref in ("midpoint", "early_clean", "hidden_shift", "hidden_final", "final_only"):
            selected = subset[subset.arm.isin(("early_hidden", ref))]
            bounds.append(dict(arm="early_hidden", ref=ref, segment=stage, **paired(selected, "mse", "arm", "early_hidden", ref)))
    pd.DataFrame(bounds).to_csv(DIAG / "matched_paired.csv", index=False)
    proof = dict(code=digest(Path(__file__)), weights=digest(root / "receipt.json"), held_windows=len(table),
                 original_files=table.file.nunique(), energy_rows=len(result), matched_rows=len(m),
                 maximum_norm_residue=worst, new_native_calls=0, independent_confirmation_opened=0)
    (DIAG / "receipt.json").write_text(json.dumps(proof, indent=2) + "\n")
    print("Verified signed energy identity and norm matching on", len(table), "issued forecasts", flush=True)


if __name__ == "__main__":
    main()
