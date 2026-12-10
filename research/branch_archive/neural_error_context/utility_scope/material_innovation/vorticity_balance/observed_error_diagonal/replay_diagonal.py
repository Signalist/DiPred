"""Freeze legal diagonal forecasts before scoring the open Poitiers development set."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from diagnose_poitiers_routing import legal_inputs
from diagonal_model import ARMS, predict, prepare
from fit_coverage import records
from fit_diagonal_correction import AUX, ROOT, SHELF, aux, load
from fit_dictionary import CONDITIONED, packet
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_query_controls import MODES, OUT as QUERIES, build
from fit_source_risk import OUT as RISK
from issue_conditioned import ContextIssuer
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from run_innovations import read_json
from sampling_context.score_context import boot, gain
from score_external import GZIP
from score_medium import METRICS
from train_prefix import configure


@torch.inference_mode()
def issue():
    observed, tag, identity = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    archived = capture(observed, tag, identity)
    issuer = ContextIssuer(0, ("expert_aligned",))
    legal = legal_inputs(observed, archived, issuer)
    scale = tuple(legal.past.new_tensor(issuer.standard[x]) for x in ("center", "scale"))
    item, p = packet(legal, scale, None, issuer.context_heads["expert_aligned"])
    prefix = aux(0, verify(AUX))
    prepared = prepare(item, prefix)
    old_base = CONDITIONED / "facility" / "poitiers"
    old = read_json(old_base / "issue.json")
    assert verify(old_base)["products"]["issue.json"] == sha_file(old_base / "issue.json")
    file = CACHE / old["forecast_cache"]
    assert sha_file(file) == old["tensor"] and identity == old["source"]
    prior = torch.load(file, map_location="cpu", weights_only=True)["expert_aligned"]
    torch.testing.assert_close(p.cpu()/VELOCITY_RATIO, prior, atol=2e-6, rtol=1e-5)
    result = dict(issued=p, frozen=legal.centers[:, 0], native=legal.native)
    registries = (SHELF / "42", RISK, QUERIES)
    sources = [verify(path) for path in registries]
    fittings = (
        (0, ARMS[0], ARMS[0], prepared),
        (0, ARMS[3], ARMS[3], prepared),
        (1, f"fractional_{ARMS[0]}", ARMS[0], prepared),
        (1, f"measured_{ARMS[0]}", ARMS[0], prepared),
        *[(2, m, ARMS[3], build(item, prefix, m)) for m in MODES],
    )
    for index, name, arm, inputs in fittings:
        key = f"0/{name}"
        path = registries[index] / key
        assert sources[index]["fits"][key] == sha_file(path / "receipt.json")
        result[name] = predict(load(path, 480), inputs, arm)[0]
    fields = {key: value.cpu()/VELOCITY_RATIO for key, value in result.items()}
    out = ROOT / "old_facility"
    out.mkdir(exist_ok=True)
    target = CACHE / f"{tag}-diagonal-correction-42.pt"
    tmp = target.with_suffix(".partial")
    torch.save(fields, tmp)
    tmp.replace(target)
    write(out / "issue.json", dict(cached_native=sha_file(HIDDEN / "capture.json"), source=identity,
                                  cache=target.name, tensor=sha_file(target), old=sha_file(old_base / "issue.json"),
                                  fitted=[sha_file(f / "receipt.json") for f in registries],
                                  auxiliary=sha_file(AUX / "receipt.json"), future_labels_read=0,
                                  new_native_denoises=0))
    return out, observed, tag, identity, fields


def run():
    out, observed, tag, identity, fields = issue()
    target_info = ARCHIVE / "target.json"
    info = read_json(target_info)
    file = CACHE / f"{tag}-labels.pt"
    assert sha_file(file) == info["labels"] and info["issue"] == identity
    assert not any(f["excluded_content"] for f in info["target_ledger"])
    actual = torch.load(file, map_location="cpu", weights_only=True)
    panel = SimpleNamespace(rows=observed["rows"], target=actual["y"], mask=actual["mask"])
    group = "poitiers_previously_used"
    data = with_columns(pd.DataFrame([line for name, point in fields.items()
                                      for line in records(panel, point, group, name, 480, 42)]))
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    table = []
    for metric in METRICS:
        values = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for ref in ("issued", "frozen"):
            for name in sorted(set(fields)-{ref}):
                table.append(dict(arm=name, reference=ref, metric=metric, **boot(values[[name, ref]], gain)))
    scores = pd.DataFrame(table)
    scores.to_csv(out / "paired.csv", index=False)
    save_receipt(out, "receipt.json", target=sha_file(target_info), old_development_facility=True,
                 code=sha_file(Path(__file__)), new_native_denoises=0, new_confirmation_opened=0)
    print(scores.query("metric=='mse'").round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
