"""Evaluate truth-assisted rotation ceilings on held sources and one opened facility."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import torch

from acquire_poitiers import CACHE, sha_file, write
from data_band import MatchedWindows
from diagnose_poitiers_routing import legal_inputs
from dictionary_ceiling import ceiling
from dictionary_head import ARMS, predict
from fit_coverage import records as facility_records
from fit_dictionary import BASIS, CONDITIONED, COVERAGE, EXPERTS, OUTPUT, ROOT, batches, packet, restore
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from hidden_cache import HiddenArchive
from issue_conditioned import ContextIssuer
from physical_scores import fit_scores
from poitiers_panel import VELOCITY_RATIO
from replay_hidden_poitiers import ARCHIVE, OUT as HIDDEN, capture, get_observed
from ridge_data import FOLDS
from sampling_context.score_context import boot, gain
from score_external import GZIP
from score_medium import METRICS
from train_prefix import configure


def rank_rows(ranks, usable, meta, scope):
    summary = meta[["file", "group", "rate"]].reset_index(drop=True).copy()
    count = usable.sum((1, 2, 3, 4)).clamp_min(1)
    summary["active_tile_rate"] = usable.float().mean((1, 2, 3, 4)).numpy()
    for name, rank in ranks.items():
        summary[name] = (rank.sum((1, 2, 3, 4))/count).numpy()
    return summary.assign(scope=scope)


def source():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, basis, experts = map(verify, (COVERAGE, BASIS, EXPERTS))
    raw, rank = [], []
    out = ROOT / "oracle_source"
    out.mkdir(exist_ok=True)
    for fold in range(len(FOLDS)):
        _, _, _, held = batches(bank, archive, fold, coverage, basis, experts)
        for panel, item, issued in held:
            fields, ranks, usable = ceiling(item, panel.data["y"])
            for name, values in {"issued": issued.cpu(), **fields}.items():
                records(raw, panel, fold, name, 0, 42, values)
            rank.append(rank_rows(ranks, usable, panel.data["rows"], panel.scope))
        print(f"Oracle on source-held fold {fold} complete", flush=True)
    data = with_columns(pd.DataFrame(raw))
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(rank, ignore_index=True).to_csv(out / "rank.csv", index=False)
    pairs = [(arm, "issued") for arm in sorted(set(data.arm)-{"issued"})]
    paired = fit_scores(data, pairs, [0])
    paired.to_csv(out / "paired.csv", index=False)
    save_receipt(out, "receipt.json", archive=sha_file(EXPERTS / "receipt.json"), source=bank.provenance,
                 code={name: sha_file(ROOT / name) for name in ("dictionary_ceiling.py", Path(__file__).name)},
                 truth_assisted=True, new_native_denoises=0, new_confirmation_opened=0)
    display = paired.query("view=='full' and rate==0 and metric=='mse'")
    print(display[["scope", "arm", "effect_pct", "group_lo", "group_hi"]].round(4).to_string(index=False), flush=True)


@torch.inference_mode()
def facility():
    observed, tag, identity = get_observed()
    assert (HIDDEN / "capture.json").is_file()
    archived = capture(observed, tag, identity)
    engine = ContextIssuer(0, ("expert_aligned",))
    data = legal_inputs(observed, archived, engine)
    standard = tuple(data.past.new_tensor(engine.standard[k]) for k in ("center", "scale"))
    item, issued = packet(data, standard, None, engine.context_heads["expert_aligned"])
    output = OUTPUT / "42"
    receipt = verify(output)
    fields = dict(issued=issued.cpu()/VELOCITY_RATIO, frozen=data.centers[:, 0].cpu()/VELOCITY_RATIO,
                  native=data.native.cpu()/VELOCITY_RATIO)
    for arm in ARMS:
        path = output / "0" / arm
        assert sha_file(path / "receipt.json") == receipt["fits"][f"0/{arm}"]
        fields[arm] = predict(restore(path, 480), item, arm)[0].cpu()/VELOCITY_RATIO
    prior = verify(CONDITIONED / "facility" / "poitiers")
    old_issue = CONDITIONED / "facility" / "poitiers" / "issue.json"
    assert prior["products"][old_issue.name] == sha_file(old_issue)
    old = pd.read_json(old_issue, typ="series")
    saved = CACHE / old["forecast_cache"]
    assert sha_file(saved) == old["tensor"] and identity == old["source"]
    old_fields = torch.load(saved, map_location="cpu", weights_only=True)
    torch.testing.assert_close(fields["issued"], old_fields["expert_aligned"], atol=2e-6, rtol=1e-5)
    out = ROOT / "facility"
    out.mkdir(exist_ok=True)
    freeze = CACHE / f"{tag}-direction-dictionary.pt"
    temporary = freeze.with_suffix(".partial")
    torch.save(fields, temporary)
    temporary.replace(freeze)
    write(out / "issue.json", dict(source=identity, tensor=sha_file(freeze), cache=freeze.name,
                                 fitted=sha_file(output / "receipt.json"), prior=sha_file(old_issue),
                                 future_labels_read=0, new_native_denoises=0))

    target = ARCHIVE / "target.json"
    proof = pd.read_json(target, typ="series")
    label = CACHE / f"{tag}-labels.pt"
    assert sha_file(label) == proof["labels"] and proof["issue"] == identity
    assert not any(row["excluded_content"] for row in proof["target_ledger"])
    y = torch.load(label, map_location="cpu", weights_only=True)
    panel = SimpleNamespace(rows=observed["rows"], target=y["y"], mask=y["mask"])
    mask = y["mask"].cuda()[:, None]
    oracle, ranks, usable = ceiling(item, y["y"].cuda()*VELOCITY_RATIO, mask)
    fields.update({name: value/VELOCITY_RATIO for name, value in oracle.items()})
    scope = "poitiers_previously_used"
    data = with_columns(pd.DataFrame([row for arm, value in fields.items()
                                    for row in facility_records(panel, value, scope, arm, 0, 42)]))
    data.to_csv(out / "physical_leads.csv.gz", index=False, compression=GZIP)
    rank_rows(ranks, usable, pd.DataFrame(observed["rows"]), scope).to_csv(out / "rank.csv", index=False)
    table = []
    for metric in METRICS:
        equal_file = data.groupby(["group", "file", "arm"])[metric].mean().unstack()
        for reference in ("issued", "frozen"):
            for name in set(fields) - {reference}:
                table.append(dict(arm=name, reference=reference, metric=metric,
                                  **boot(equal_file[[name, reference]], gain)))
    paired = pd.DataFrame(table).sort_values(["metric", "reference", "arm"])
    paired.to_csv(out / "paired.csv", index=False)
    save_receipt(out, "receipt.json", target=sha_file(target), old_facility=True, truth_assisted=True,
                 code={name: sha_file(ROOT / name) for name in ("dictionary_ceiling.py", Path(__file__).name)},
                 new_native_denoises=0, new_confirmation_opened=0)
    print(paired.query("metric=='mse'").round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("source", "facility"))
    args = parser.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    (source if args.panel == "source" else facility)()
