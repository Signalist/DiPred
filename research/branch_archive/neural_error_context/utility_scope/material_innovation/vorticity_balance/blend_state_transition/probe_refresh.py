"""Measure how quickly an offline true-state refresh loses value as it ages."""

import numpy as np
import pandas as pd
import torch
from PIL import Image

from acquire_poitiers import sha_file
from analyze_alignment import render
from data_band import MatchedWindows
from edge_state import expand
from episode_model import coarse
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import evaluation_inputs
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import BASE, weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import HiddenArchive
from physical_fields import SCOPES
from probe_transition import OUT as PROBE, ROOT, execute
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT / "offline_refresh"
GAPS = (1, 2, 4, 8, 20)


def forecast(kernel, residual, gap):
    first = residual[:, :, :1]
    state = first
    result = [torch.zeros_like(first)]
    for lead in range(1, 20):
        estimate = execute(kernel, state)
        result.append(estimate)
        # The newly scored truth can influence only later physical leads.
        state = residual[:, :, lead:lead+1] if lead % gap == 0 else estimate
    return torch.cat(result, dim=2)


@torch.inference_mode()
def run():
    identity = verify(PROBE)
    reference = checked(PROBE, "physical_leads.csv.gz")
    trained = checked(PROBE, "operators.csv")
    assert identity["new_native_denoises"] == 0
    trained = trained[trained.arm.eq("spatial")].sort_values(["output", "index"])
    weights_by_group = {k: torch.as_tensor(v.weight.to_numpy(), dtype=torch.float32, device="cuda").reshape(2, 2, 3, 3)
                        for k, v in trained.groupby(["fold", "medium", "rate"])}
    coverage, stats, experts, aux = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    refs, _ = reference_receipts()
    source = MatchedWindows()
    archive = HiddenArchive()
    combo = weights()
    output = []
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(source, archive, fold, coverage, stats, experts)
        fixed = FrozenReference(fold, refs)
        short = auxiliary(fold, aux)["forward"]
        for panel, item, p in held:
            if panel.scope not in SCOPES:
                continue
            point = p if panel.scope == SCOPES[0] else fixed.replay(item)[1]
            case, _, rows = evaluation_inputs(panel, item, fold, point, combo, archive, short)
            r = coarse(panel.data["y"] - case.anchor)
            medium = rows.medium.iloc[0]
            for name, q in ((BASE, case.anchor), ("native", panel.data["refs"]["native"])):
                records(output, panel, fold, name, 0, 42, q.cpu())
            for gap in GAPS:
                result = torch.empty_like(r)
                for rate, data in rows.groupby("rate"):
                    slots = data.index.to_list()
                    result[slots] = forecast(weights_by_group[(fold, medium, rate)], r[slots], gap)
                arm = f"oracle_refresh_{gap}"
                records(output, panel, fold, arm, 1, 42, (case.anchor + expand(result)).cpu())
    full = with_columns(pd.DataFrame(output))
    anchor_parity(full, reference, BASE, BASE)
    anchor_parity(full, reference, "oracle_refresh_1", "oracle_previous_spatial")
    anchor_parity(full[full.lead.gt(1)], reference[reference.lead.gt(1)], "oracle_refresh_20", "oracle_initial_spatial")
    key = ["scope", "fold", "file", "group", "boundary", "rate", "lead"]
    base = full[full.arm.eq(BASE)].set_index(key).mse
    bits = []
    for gap in GAPS:
        actual = full[(full.arm.eq(f"oracle_refresh_{gap}")) & full.lead.gt(1)][[*key, "mse"]].copy()
        actual["reference_mse"] = base.loc[pd.MultiIndex.from_frame(actual[key])].to_numpy()
        actual["refresh_gap"] = gap
        actual["age_frames"] = (actual.lead-2).mod(gap)+1
        actual["age_s"] = .02*actual.rate*actual.age_frames
        bits.append(actual)
    table = pd.concat(bits, ignore_index=True)
    keys = ["scope", "rate", "refresh_gap", "age_frames", "age_s"]
    age = table.groupby([*keys, "file"])[["mse", "reference_mse"]].mean().groupby(level=keys).mean().reset_index()
    age["mse_improvement_pct"] = 100 * (1 - age.mse / age.reference_mse)
    which = ["scope", "refresh_gap"]
    totals = table.groupby([*which, "file"])[["mse", "reference_mse"]].mean().groupby(level=which).mean()
    totals["mse_improvement_pct"] = 100 * (1 - totals.mse / totals.reference_mse)
    OUT.mkdir(exist_ok=True)
    full.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    table.to_csv(OUT / "ages_raw.csv.gz", index=False, compression=GZIP)
    age.to_csv(OUT / "age_summary.csv", index=False)
    totals.to_csv(OUT / "gap_summary.csv")
    legend = {"native": "Native DiPred", BASE: "Frozen blend", **{
        f"oracle_refresh_{k}": f"Offline refresh every {k} frames" for k in GAPS}}
    for (scope, rate), part in full.groupby(["scope", "rate"]):
        series = part.groupby(["arm", "file", "lead"]).mse.mean().groupby(level=["arm", "lead"]).mean().unstack("arm")
        render(series, legend, OUT / f"{scope}_{rate}")
    imgs = list(OUT.glob("*.png"))
    assert len(imgs) == 8 and all(Image.open(p).size == (1500, 600) for p in imgs)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), transition=sha_file(PROBE / "receipt.json"),
                 gap=list(GAPS), true_update_after_scored_frame=True, new_native_denoises=0, new_confirmation_opened=0)
    print(totals.round(5).to_string(), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
