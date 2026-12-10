"""Verify receipts, real frozen forecast replay and all plotted physical leads."""

import json
from pathlib import Path
from statistics import median
from time import perf_counter

import pandas as pd
from PIL import Image
import torch

from fit_dynamic import setup
from fit_phase import save, trusted
from predict_mask_residual import correct, load_head
from stage_refinement_fields import filestamp
from support_utility import LOCAL, TAG, past_fields


HERE = Path(__file__).resolve().parent
MAIN = {
    "clock_stress": ("clock_stress.py", "CLOCK_PROTOCOL.md"),
    "matched_geometry": ("matched_geometry.py", "GEOMETRY_PROTOCOL.md"),
    "mask_fit": ("train_mask_robustness.py", "MASK_TRAINING_PROTOCOL.md"),
    "region_results": ("support_utility.py", "PROTOCOL.md"),
}
MODES = ("clean_control", "random_gaps", "gaps_and_visibility")


def verify_products(roots):
    total = 0
    for root in roots:
        if not (root / "receipt.json").is_file():
            continue
        note = json.loads((root / "receipt.json").read_text())
        for name, digest in note.get("products", {}).items():
            assert digest == filestamp(root / name), (root, name)
            total += 1
    return total


def elapsed(model, packet):
    device = next(model.parameters()).device
    for _ in range(2):
        correct(model, "gaps_and_visibility", packet)
    timings = []
    for _ in range(8):
        start = perf_counter()
        correct(model, "gaps_and_visibility", packet)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        timings.append(1000 * (perf_counter() - start))
    return median(timings)


def run():
    setup()
    torch.set_num_threads(4)
    for folder, (code, protocol) in MAIN.items():
        note = json.loads((HERE / folder / "receipt.json").read_text())
        assert note["code"] == filestamp(HERE / code)
        assert note["protocol"] == filestamp(HERE / protocol)
        assert note["new_native_denoises"] == note["new_confirmation_opened"] == 0
    partial_code = json.loads((HERE / "observed_masks" / "receipt.json").read_text())
    assert partial_code["source_code"] == filestamp(HERE / "extract_observed_masks.py")
    count = verify_products([p.parent for p in HERE.rglob("receipt.json") if p.parent.name != "audit"])
    models = list((HERE / "mask_fit").glob("*/*/step*.pt"))
    assert len(models) == len(MODES) * 4 * 2
    plotted = pd.read_csv(HERE / "figures" / "plotted_points.csv")
    assert plotted.groupby(["panel", "arm"]).lead.apply(lambda a: list(a) == list(range(1, 21))).all()
    images = sorted((HERE / "figures").glob("*.png"))
    assert len(images) == plotted.panel.nunique() * 2
    for path in images:
        with Image.open(path) as img:
            assert img.size == (1500, 600)

    raw, field, valid, mask_note, prior = past_fields()
    x = field["observed"]
    packet = {**{k: field[k] for k in ("observed", "native", "history", "anchor")},
              "rate": torch.full((len(x),), 2), "valid": valid}
    receipt = trusted(HERE / "mask_fit", "leads.csv.gz")
    issue = LOCAL / f"source-mask-fit-local-{TAG}.pt"
    assert filestamp(issue) == receipt["issued"]
    expected = torch.load(issue, map_location="cpu", weights_only=True)[384]
    differences = {}
    for mode in MODES:
        path = HERE / "mask_fit" / "3" / mode / "step384.pt"
        model = load_head(path, "cuda")
        result = correct(model, mode, packet)
        scaled = result / field["velocity_ratio"]
        torch.testing.assert_close(scaled, expected[mode], rtol=0, atol=2e-7)
        cpu_model = load_head(path, "cpu")
        cpu = correct(cpu_model, mode, packet) / field["velocity_ratio"]
        torch.testing.assert_close(cpu, expected[mode], rtol=0, atol=2e-7)
        differences[mode] = dict(cuda=float((scaled - expected[mode]).abs().max()),
                                 cpu=float((cpu - expected[mode]).abs().max()))
        try:
            correct(model, mode, {**packet, "future_velocity": torch.empty(0)})
        except ValueError:
            pass
        else:
            raise AssertionError("Extra tensors were accepted")
    timing = dict(gpu=torch.cuda.get_device_name(),
                  cuda_batch_ms=elapsed(model, packet), cpu_batch_ms=elapsed(cpu_model, packet),
                  windows=len(x), batch=12, repeats=8)
    out = HERE / "audit"
    out.mkdir(exist_ok=True)
    save(out, code=filestamp(__file__), inference_code=filestamp(HERE / "predict_mask_residual.py"),
         observed_mask=mask_note["masks_sha256"], corrected_issue=receipt["issued"],
         verified_products=count, weights=len(models), frames=20, figures=[p.name for p in images],
         samples=len(x), max_abs_physical_diff=differences, new_native_denoises=0,
         future_values_read=0, new_confirmation_opened=0, timing=timing)
    print(json.dumps(differences, indent=2))


if __name__ == "__main__":
    run()
