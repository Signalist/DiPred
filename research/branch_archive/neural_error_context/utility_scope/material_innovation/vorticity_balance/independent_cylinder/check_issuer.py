"""Compare the external issuer against real previously issued controlled-cylinder windows."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import HERE, sha_file, write
from issue_external import ExternalForecaster
from issue_prospective_band import paths, validate_issue
from lock_models import LOCK, lock_models
from run_innovations import read_json
from score_timing import CACHE as FORCING_CACHE, FORCING
from train_prefix import configure


def main():
    lock_models()
    configure()
    predictor = ExternalForecaster()
    issue, _ = paths()
    stamp = validate_issue(issue)
    previous = torch.load(issue, map_location="cpu", weights_only=False)
    meta = pd.DataFrame(previous["rows"])
    rows = []
    for rate, chosen in meta.groupby("rate"):
        ix = chosen.index[:2].tolist()
        plain, learned, _ = predictor(previous["x"][ix].cuda(), int(rate))
        for tag, actual in (("native", plain["native"]), *((s, a["full"]) for s, a in learned.items())):
            archive = previous["shared"]["native"] if tag == "native" else previous["predictions"][tag]["full"]
            delta = actual-archive[ix]
            rms = float(delta.square().mean().sqrt())
            maximum = float(delta.abs().max())
            assert rms < .001 and maximum < .006
            rows.append(dict(rate=int(rate), group=tag, fields=len(ix), rms=rms, max_abs=maximum))
    old = read_json(FORCING / "issue.json")
    file = FORCING_CACHE / old["issued_path"]
    assert sha_file(file) == old["issued_sha256"]
    forcing = torch.load(file, map_location="cpu", weights_only=False)
    for rate in (1, 2):
        selection = [j for j, r in enumerate(forcing["rows"]) if r["rate"] == rate][:2]
        _, scored, _ = predictor(forcing["x"][selection].cuda(), rate)
        for seed, forecast in scored.items():
            for actual, cached in (("rec_aligned", "motion_support"), ("par_aligned", "motion_parallel")):
                delta = forecast[actual] - forcing["prediction"][f"{cached}__{seed}"][selection]
                rms = float(delta.square().mean().sqrt())
                maximum = float(delta.abs().max())
                assert rms < .001 and maximum < .006
                rows.append(dict(rate=int(rate), group=f"{seed}_{actual}", fields=len(selection),
                                 rms=rms, max_abs=maximum))
    path = HERE / "issuer_audit.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    write(HERE / "issuer_audit.json", dict(code=sha_file(Path(__file__)), sources={
        "same_facility": stamp["tensor"], "forcing": old["issued_sha256"]}, audit=sha_file(path), models=sha_file(LOCK),
        comparisons=sum(r["fields"] for r in rows), old_windows=8, old_native_denoises=32,
        external_velocity_values_read=0))
    print("Verified", sum(r["fields"] for r in rows), "previously issued physical fields", flush=True)


if __name__ == "__main__":
    main()
