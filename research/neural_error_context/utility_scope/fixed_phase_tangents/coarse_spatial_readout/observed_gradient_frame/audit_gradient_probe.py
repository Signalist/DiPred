"""Verify strict inputs, energy matching, physical scores, and plotted leads."""

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF, load_fold
from fit_dynamic import setup
from fit_phase import save, trusted
from issue_gradient_probe import issue, load
from run_gradient_probe import HERE, MATCHED, OUT, TRANSFER, archive
from stage_refinement_fields import filestamp


def packet(fields, reference):
    return dict(observed=fields["x"], native=fields["b"], history=fields["h"], hidden=reference,
                rate=torch.tensor([r["rate"] for r in fields["rows"]]))


@torch.inference_mode()
def run():
    setup()
    torch.set_num_threads(4)
    original = trusted(OUT, "physical_leads.csv.gz")
    note = trusted(TRANSFER, "registration.csv")
    records = torch.load(archive(note, "packet_file", "packet_sha256"), map_location="cpu", weights_only=True)
    all_actual = []
    maximum = 0
    for fold in (0, 1, 2):
        measured, _ = load_fold(fold)
        m, _, _ = measured["held"]
        scopes = {"measured_original": (m, m["hidden"])}
        for tag, r in records.items():
            j, scope = tag.split("/")
            if int(j) == fold:
                scopes[scope] = r, r["direct"]
        auxiliary = HALF / str(fold) / "auxiliary" / "outer"
        weights = load(OUT / str(fold) / "probe.pt")
        seal = trusted(OUT / str(fold), "probe.pt")
        old = torch.load(archive(seal, "issue", "issue_sha256"), map_location="cpu", weights_only=True)
        for scope, (q, ref) in scopes.items():
            lawful = packet(q, ref)
            if scope == "measured_original":
                try:
                    issue(dict(lawful, future=measured["held"][1]), auxiliary, weights)
                except ValueError as e:
                    assert str(e).startswith("Expected only")
                else:
                    raise AssertionError("The packet accepted future velocities")
            result = issue(lawful, auxiliary, weights)
            main = (result["gradient_signed"]-ref).square().mean((1, 3, 4))
            for arm in MATCHED:
                check = (result[arm+"_matched"]-ref).square().mean((1, 3, 4))
                torch.testing.assert_close(main, check, atol=1e-10, rtol=3e-5)
            meta = pd.DataFrame(q["rows"])[["group","file","boundary","rate"]]
            for arm, r in result.items():
                previous = old[scope][arm]
                maximum = max(maximum, (r-previous).abs().max().item())
                torch.testing.assert_close(r, previous, atol=6e-7, rtol=4e-6)
                all_actual.append(meta.assign(fold=fold, scope=scope, arm=arm))
    checked = pd.concat(all_actual, ignore_index=True)
    raw = pd.read_csv(OUT / "physical_leads.csv.gz", low_memory=False)
    k = ["scope", "fold", "group", "file", "boundary", "rate", "arm"]
    scored = raw.groupby(k).lead.agg(["nunique", "size"]).reset_index()
    joined = scored.merge(checked, on=k, validate="one_to_one")
    assert len(joined) == len(checked) and joined["size"].eq(20).all() and joined["nunique"].eq(20).all()
    assert np.isfinite(raw.mse).all()
    plots = HERE / "figures"
    plotted = trusted(plots, "plotted_points.csv")
    assert plotted["source"] == original["products"]["physical_leads.csv.gz"]
    points = pd.read_csv(plots / "plotted_points.csv")
    assert points.groupby(["scope", "kind", "arm"]).lead.nunique().eq(20).all()
    dest = HERE / "audit"
    dest.mkdir(exist_ok=True)
    save(dest, code=filestamp(__file__), features=filestamp(HERE / "gradient_features.py"),
         issuer=filestamp(HERE / "issue_gradient_probe.py"),
         source=filestamp(OUT / "receipt.json"), plots=filestamp(plots / "receipt.json"),
         reproduced_window_model_pairs=len(joined), reproduced_leads=20*len(joined),
         maximum_field_difference=maximum, rejects_future_input=True,
         new_native_denoises=0, new_confirmation_opened=0)
    print("Independent observed-only issuance verified", 20*len(joined), "leads.", flush=True)


if __name__ == "__main__":
    run()
