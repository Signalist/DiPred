"""Score matched stability-bound and zero-initialization refits."""

from pathlib import Path


from acquire_poitiers import sha_file, write
from fit_spectral_state import ARMS, OUT
from regime_data import CENTER, HISTORY
from score_components import checked
from score_views import save

ROOT = Path(__file__).resolve().parent


def main():
    source = OUT / "42"
    rows = checked(source, "physical_leads.csv.gz")
    pairs = [(arm, reference) for arm in ARMS for reference in
             ("native", CENTER, HISTORY, "source_history", "expanded_source_two", "expanded_blank", "shared_recurrent")]
    pairs.extend(("spectral_recurrent", b) for b in ARMS if b != "spectral_recurrent")
    labels = {
        "native": "Native DiPred", CENTER: "Released strongest forecast",
        "source_history": "Fixed source two directions", "expanded_blank": "Expanded direct",
        "shared_recurrent": "Frobenius stability", "spectral_recurrent": "Spectral stability",
        "spectral_parallel": "Spectral parallel control", "spectral_zero_initial": "Spectral zero initial",
    }
    summary = save(ROOT / "spectral_score", rows, pairs, labels,
                   dict(code=sha_file(__file__), fit=sha_file(source / "receipt.json")))
    report = checked(source, "initial_state.csv")
    mean = report.groupby(["scope", "file", "rate", "lead", "step"])[["init_rms", "state_rms"]].mean()
    mean = mean.groupby(level=["scope", "rate", "lead", "step"]).mean().reset_index()
    mean["init_rms_fraction"] = mean.init_rms / mean.state_rms
    artifact = ROOT / "spectral_memory.csv"
    mean.to_csv(artifact, index=False)
    write(ROOT / "spectral_memory_receipt.json", dict(fit=sha_file(source / "receipt.json"), code=sha_file(__file__),
          products={artifact.name: sha_file(artifact)}))
    subset = summary.query("rate==0 & checkpoint==480 & view=='full' & metric=='mse' & arm=='spectral_recurrent'")
    print(subset[["scope", "reference", "effect_pct", "file_lo", "file_hi", "group_lo", "group_hi"]]
          .round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
