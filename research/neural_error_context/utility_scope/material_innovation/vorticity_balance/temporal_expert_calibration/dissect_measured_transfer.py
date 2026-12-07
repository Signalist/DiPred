"""Separate reference coordinates, residual alignment and update energy on measured files."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_operator import predict
from fit_signed_state import inputs, readouts
from fit_smoother import targets
from local_context_operator import observed_features, query_features
from measured_replay import EXPANDED, OUT as ALREADY, STRONG, cache, models, observations
from physical_scores import fit_scores
from regime_data import CENTER, HISTORY
from run_innovations import read_json
from score_external import GZIP

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "measured_transfer_attribution"
ARMS = {
    "query_release_add_release": (CENTER, CENTER),
    "query_release_add_measured": (CENTER, STRONG),
    "query_measured_add_release": (STRONG, CENTER),
    "query_measured_add_measured": (STRONG, STRONG),
}


@torch.no_grad()
def fields(packet, nets, helper):
    data = packet["x"].cuda()
    ref = {name: v.cuda() for name, v in packet["refs"].items()}
    rates = torch.as_tensor(packet["rows"].rate.to_numpy(), dtype=torch.long, device=data.device)
    a, e = (torch.cat(z) for z in zip(*(observed_features(x, helper) for x in data.split(8))))
    results = {}
    for choice in (CENTER, STRONG):
        q, d = query_features(data, ref[choice], ref[HISTORY], ref["native"], rates)
        p = dict(c=ref[choice], features=(a, e, q, d))
        output = []
        for members in nets:
            parts = [predict(v, p, list(range(len(data))), "solve_aligned") for name, v in members.items()
                     if name.endswith("_signed")]
            assert len(parts) == 3
            output.append(torch.stack(parts).mean(dim=0) - ref[choice].cpu())
        results[choice] = output
    return results


def utility(truth, forecast, addition):
    e = truth - forecast
    dims = (1, 2, 3, 4)

    def dynamic(p):
        return p - p.mean(dim=2, keepdim=True)

    out = []
    for scope, (y, d) in (
        ("full", (e, addition)), ("dynamic", (dynamic(e), dynamic(addition))),
        ("average_field", (e.mean(dim=2, keepdim=True), addition.mean(dim=2, keepdim=True))),
        ("first", (e[:, :, :1], addition[:, :, :1])), ("late5", (e[:, :, -5:], addition[:, :, -5:])),
    ):
        a = y.square().mean(dims)
        power = d.square().mean(dims)
        alignment = 2 * (y*d).mean(dims)
        exact = (y-d).square().mean(dims)
        answer = alignment - power
        assert torch.allclose(a - exact, answer, rtol=2e-5, atol=2e-8)
        out.append((scope, a, power, alignment, answer))
    return out


def run():
    channels, evidence = observations()
    members, references = models()
    prior = read_json(ALREADY/"receipt.json")
    assert read_json(ALREADY/"frozen.json")["models"] == references
    OUT.mkdir(parents=True, exist_ok=True)
    spec = OUT/"frozen.json"
    provenance = dict(code=sha_file(__file__), protocol=sha_file(ROOT/"TRANSFER_ANCHOR_PROTOCOL.md"),
                      parent=sha_file(ALREADY/"receipt.json"), inputs=evidence, branches=references)
    if spec.exists():
        assert read_json(spec) == provenance
    else:
        write(spec, provenance)
    helper = Support()
    issued = {group: fields(packet, members, helper) for group, packet in channels.items()}

    old, old_id = targets("measured")
    new, version = cache(EXPANDED, "target.json")
    assert prior["truth"] == [old_id, version]
    raw, components = [], []
    for (scope, packet), labels in zip(channels.items(), (old, new["y"])):
        packet["y"] = labels
        hand = packet["refs"]
        identifiers = packet["rows"][["file", "group", "rate", "boundary"]]
        metadata = inputs(packet, list(range(len(labels))))
        for name, ref in hand.items():
            raw.extend(dict(r, scope=scope) for r in readouts(metadata, ref, name, 0, 42, "measured", 0))
        for arm, (query, add) in ARMS.items():
            for seed, d in zip((42, 7, 109), issued[scope][query]):
                v = hand[add]
                raw.extend(dict(r, scope=scope) for r in readouts(metadata, v+d, arm, 0, seed, "measured", 0))
                for view, error, size, align, net in utility(labels, v, d):
                    tags = identifiers.assign(scope=scope, arm=arm, query=query, anchor=add, view=view, seed=seed)
                    components.append(tags.assign(anchor_mse=error.numpy(), correction_energy=size.numpy(),
                                                  twice_dot=align.numpy(), net_improvement=net.numpy()))
    forecast = pd.DataFrame(raw)
    forecast = forecast.assign(first=forecast.mse.where(forecast.lead.eq(1)), early5=forecast.mse.where(forecast.lead.le(5)),
                               late5=forecast.mse.where(forecast.lead.ge(16)))
    cols = ["scope", "file", "rate", "boundary", "arm", "seed"]
    assert not forecast.duplicated(cols + ["lead"]).any() and forecast.groupby(cols).lead.nunique().eq(20).all()
    pairs = [(a, b) for a in ARMS for b in (CENTER, STRONG, HISTORY, "simple_refit", "strong_state_history")]
    pairs += [("query_measured_add_measured", "query_release_add_measured"),
              ("query_measured_add_release", "query_release_add_release")]
    results = fit_scores(forecast, pairs, (960,))
    decomposition = pd.concat(components, ignore_index=True)
    summary = decomposition.groupby(["scope", "arm", "view", "file"])[
        ["anchor_mse", "correction_energy", "twice_dot", "net_improvement"]].mean()
    summary = summary.groupby(level=[0, 1, 2]).mean()
    normalized = 100 * summary.div(summary.anchor_mse, axis=0)
    files = {"physical_leads.csv.gz": forecast, "paired.csv": results, "utility.csv.gz": decomposition,
             "utility_summary.csv": normalized.reset_index()}
    for name, table in files.items():
        table.to_csv(OUT/name, index=False, compression=GZIP if name.endswith(".gz") else None)
    print(normalized.xs("full", level="view").round(4).to_string(), flush=True)
    write(OUT/"receipt.json", dict(frozen=sha_file(spec), new_native_denoises=0, new_confirmation_opened=0,
          products={name: sha_file(OUT/name) for name in files}))


if __name__ == "__main__":
    run()
