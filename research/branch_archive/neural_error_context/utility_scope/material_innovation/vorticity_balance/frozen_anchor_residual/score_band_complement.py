"""Measure the future-label-only limit of scalar gating within the four fixed bands."""

import numpy as np

from acquire_poitiers import sha_file
from audit_history_complement import OUT as AUDIT
from fit_horizon_state import save_receipt
from frozen_reference import ROOT
from physical_fields import KEYS
from score_components import checked
from score_external import GZIP

OUT = ROOT / "band_complement_ceiling"


def run():
    trace = checked(AUDIT, "held_band_terms.csv.gz")
    trace["band_oracle_weight"] = (trace.band_twice_alignment / (2 * trace.band_energy.clip(lower=1e-18))).clip(0, 1)
    a = trace.band_oracle_weight
    trace["band_oracle_mse"] = trace.band_history - a * trace.band_twice_alignment + a.pow(2) * trace.band_energy
    trace["strong_frozen"] = trace.band_history - trace.band_twice_alignment + trace.band_energy
    costs = ["band_oracle_mse", "oracle_per_window", "source_medium", "band_history", "strong_frozen"]
    assert (trace.band_oracle_mse <= trace.oracle_per_window + 1e-14).all()
    by_window = trace.groupby(["scope", *KEYS])[costs].sum().reset_index()
    assert by_window.groupby("scope").size().eq(64).all()
    file_effects = by_window.groupby(["scope", "file"])[costs].mean().reset_index()
    by_scope = file_effects.groupby("scope")[costs].mean()
    by_scope["band_oracle_vs_source_mix_pct"] = 100 * (1 - by_scope.band_oracle_mse / by_scope.source_medium)
    by_scope["window_oracle_vs_source_mix_pct"] = 100 * (1 - by_scope.oracle_per_window / by_scope.source_medium)
    by_scale = trace.groupby(["scope", "rate", "band", "file"]).band_oracle_weight.mean().groupby(level=[0, 1, 2]).mean()
    recorded = checked(AUDIT, "physical_leads.csv.gz")
    m = recorded.groupby(["scope", "arm", "file"]).mse.mean().groupby(level=[0, 1]).mean()
    for scope in by_scope.index:
        for column in ("oracle_per_window", "source_medium", "strong_frozen"):
            np.testing.assert_allclose(by_scope.loc[scope, column], m.loc[scope, column], rtol=5e-7)
    OUT.mkdir(exist_ok=True)
    trace.to_csv(OUT / "band_oracle_trace.csv.gz", index=False, compression=GZIP)
    by_scope.to_csv(OUT / "absolute.csv")
    by_scale.to_csv(OUT / "band_weights.csv")
    file_effects.to_csv(OUT / "file_scores.csv", index=False)
    save_receipt(OUT, "receipt.json", code=sha_file(__file__), audit=sha_file(AUDIT / "receipt.json"),
                 oracle_uses_future_labels=True, new_native_denoises=0, new_confirmation_opened=0)
    print(by_scope.to_string(), flush=True)


if __name__ == "__main__":
    run()
