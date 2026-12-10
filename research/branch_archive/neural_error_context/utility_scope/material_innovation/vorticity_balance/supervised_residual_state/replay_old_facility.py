"""Freeze legal state corrections before scoring the already used Poitiers panel."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from diagnose_poitiers_routing import legal_inputs
from fit_coverage import records
from fit_dictionary import CONDITIONED, packet
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_supervised import ROOT, SHELF, fixed_probe, restore as restore_supervised
from fit_terminal import OUT, assign_donors, restore as restore_terminal
from issue_conditioned import ContextIssuer
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP
from score_medium import METRICS
from state_model import ARMS as SUPERVISED, predict
from terminal_state import ARMS, choices, infer
from train_prefix import configure


@torch.inference_mode()
def legal_forecasts():
    observed, tag, identity = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    archived = capture(observed, tag, identity)
    forecaster = ContextIssuer(0, ("expert_aligned",))
    data = legal_inputs(observed, archived, forecaster)
    scale = tuple(data.past.new_tensor(forecaster.standard[name]) for name in ("center", "scale"))
    item, p = packet(data, scale, None, forecaster.context_heads["expert_aligned"])
    fields = dict(issued=p, frozen=data.centers[:, 0], native=data.native)
    supervised = SHELF / "42"
    sources = verify(supervised), verify(OUT)
    for arm in SUPERVISED:
        loc = supervised / "0" / arm
        assert sha_file(loc / "receipt.json") == sources[0]["fits"][f"0/{arm}"]
        fields[arm] = predict(restore_supervised(loc, 480), item, arm)[0]
    meta = pd.DataFrame(observed["rows"]).assign(medium="measured", rate=2)
    if "boundary" not in meta:
        meta["boundary"] = meta.origin+19*meta.rate
    donor = assign_donors(meta)
    views = choices(*(archived[name].to(p) for name in ("clean", "hidden")), donor)
    for arm, features in zip(ARMS, views):
        loc = OUT / "0" / arm
        assert sha_file(loc / "receipt.json") == sources[1]["fits"][f"0/{arm}"]
        state = infer(restore_terminal(loc, 480), item, features)
        fields[f"free_{arm}"] = p+state
        fields[f"fixed_{arm}"] = fixed_probe(item, state, p, "current")
    fields = {name: field.cpu()/VELOCITY_RATIO for name, field in fields.items()}
    earlier = CONDITIONED / "facility" / "poitiers"
    old = read_json(earlier / "issue.json")
    assert verify(earlier)["products"]["issue.json"] == sha_file(earlier / "issue.json")
    file = CACHE / old["forecast_cache"]
    assert sha_file(file) == old["tensor"] and identity == old["source"]
    point = torch.load(file, map_location="cpu", weights_only=True)["expert_aligned"]
    torch.testing.assert_close(fields["issued"], point, atol=2e-6, rtol=1e-5)
    out = ROOT / "old_facility"
    out.mkdir(exist_ok=True)
    file = CACHE / f"{tag}-supervised-state-42.pt"
    stage = file.with_suffix(".partial")
    torch.save(fields, stage)
    stage.replace(file)
    write(out / "issue.json", dict(source=identity, cache=file.name, tensor=sha_file(file),
                                  fitted=[sha_file(p / "receipt.json") for p in (supervised, OUT)],
                                  old=sha_file(earlier / "issue.json"), future_labels_read=0,
                                  new_native_denoises=0))
    return out, observed, tag, identity, fields


def run():
    out, observed, tag, identity, fields = legal_forecasts()
    target = ARCHIVE / "target.json"
    proof = read_json(target)
    label = CACHE / f"{tag}-labels.pt"
    assert sha_file(label) == proof["labels"] and proof["issue"] == identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    truth = torch.load(label, map_location="cpu", weights_only=True)
    panel = SimpleNamespace(rows=observed["rows"], target=truth["y"], mask=truth["mask"])
    scope = "poitiers_previously_used"
    output = with_columns(pd.DataFrame([row for name, field in fields.items()
                                        for row in records(panel, field, scope, name, 480, 42)]))
    output.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    table = []
    for metric in METRICS:
        mean = output.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for ref in ("issued", "frozen"):
            for arm in sorted(set(fields)-{ref}):
                table.append(dict(arm=arm, reference=ref, metric=metric, **boot(mean[[arm, ref]], gain)))
    scores = pd.DataFrame(table)
    scores.to_csv(out / "paired.csv", index=False)
    save_receipt(out, "receipt.json", code=sha_file(Path(__file__)), target=sha_file(target),
                 previous_use=True, new_native_denoises=0, new_confirmation_opened=0)
    print(scores.query("metric=='mse'").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
