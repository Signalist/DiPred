"""Replay both fitted readers under paired query and add-back reference interventions."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pandas as pd
import torch

from field_data import development
from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_assay import long_rows, measures
from score_innovation_assay import files, shared_clock
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_full_field import SEEDS


HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
REFS = ("strong", "midpoint")
transfer_spec = spec_from_file_location("mixed_clock_transfer_replay", HERE.parent/"mixed_clock_transfer/replay.py")
assert transfer_spec is not None and transfer_spec.loader is not None
transfer = module_from_spec(transfer_spec)
transfer_spec.loader.exec_module(transfer)



def read_correction(model, name, seed, source):
    correction = torch.empty_like(source["center"])
    weights = {}
    for group, rows in source["meta"].groupby("group"):
        ids = rows.index.to_numpy()
        folder = transfer.points(seed, int(group), name)
        trusted(folder, "step384.pt")
        path = folder / "step384.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        correction[ids], _ = model(source["query"]["empty_recurrent"][ids], source["scale"][ids], True)
        weights[int(group)] = filestamp(path)
    assert correction.isfinite().all()
    return correction.cpu(), weights


def score(seeds):
    augmented = seeds.assign(first=seeds.mse.where(seeds.lead.eq(1)),
                             early5=seeds.mse.where(seeds.lead.le(5)), late5=seeds.mse.where(seeds.lead.ge(16)))
    splits = {"full": augmented}
    splits.update({f"rate{r}": g for r, g in augmented.groupby("rate")})
    splits.update({f"matched{r}": g for r, g in shared_clock(augmented).groupby("rate")})
    results = []
    for clock, split in splits.items():
        metrics = ("mse",) if clock.startswith("matched") else ("mse", "first", "early5", "late5", "dynamic", "lag1", "lag4")
        fields = files(split, ["arm"], metrics)
        for metric in metrics:
            values = fields[metric].unstack("arm")
            for name in transfer.NEW:
                for query in REFS:
                    for receiver in REFS:
                        row = f"{name}/{query}/{receiver}"
                        comparison = [f"fixed/{receiver}"]
                        if receiver == "strong":
                            comparison.append(f"{name}/midpoint/midpoint")
                            if query == "midpoint":
                                comparison.append(f"{name}/strong/strong")
                        for ref in dict.fromkeys(comparison):
                            if row == ref:
                                continue
                            results.append(dict(clock=clock, metric=metric, arm=row, reference=ref,
                                                **boot(values[[row, ref]], gain)))
    return pd.DataFrame(results)


@torch.no_grad()
def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    p = dict(development(Support()))
    source = p["strong"]
    meta = source["meta"]
    assert meta.equals(p["midpoint"]["meta"]) and torch.equal(source["truth"], p["midpoint"]["truth"])
    y = source["truth"].cpu()
    fields = {name: packet["center"].cpu() for name, packet in p.items()}
    torch.testing.assert_close(fields["strong"], source["references"]["frozen_spatial"])
    torch.testing.assert_close(fields["midpoint"], source["references"]["midpoint_spatial"])
    base = fields["strong"]
    mask = torch.ones_like(y[:, :1])
    rows = []
    change = []
    weights = {}
    for seed in SEEDS:
        for name, cls in transfer.NEW.items():
            model = cls().cuda()
            inferred = {}
            for query, packet in p.items():
                inferred[query], sha = read_correction(model, name, seed, packet)
                if query == "strong":
                    weights[f"{seed}/{name}"] = sha
                assert weights[f"{seed}/{name}"] == sha
                for receiver, reference in fields.items():
                    d = inferred[query]
                    rows.append(long_rows(meta, seed, "current_reference_intervention", f"{name}/{query}/{receiver}",
                                          measures(y, reference+d, mask, base, reference+d-base)))
            gap = inferred["strong"]-inferred["midpoint"]
            g = gap.square().mean((1, 3, 4))
            for window, lead in enumerate(g.tolist()):
                for i, value in enumerate(lead, 1):
                    change.append(dict(**meta.iloc[window].to_dict(), arm=name, seed=seed, lead=i, correction_mse=value))
        for name, val in fields.items():
            rows.append(long_rows(meta, seed, "current_reference_intervention", f"fixed/{name}",
                                  measures(y, val, mask, base, val-base)))
        native = source["references"]["native"]
        rows.append(long_rows(meta, seed, "current_reference_intervention", "native",
                              measures(y, native, mask, base, native-base)))
    raw = pd.concat(rows, ignore_index=True)
    id_ = ["file", "group", "rate", "origin", "boundary", "seed", "arm"]
    assert not raw.duplicated(id_+["lead"]).any()
    assert raw.groupby(id_).lead.nunique().eq(20).all()
    OUT.mkdir(exist_ok=True)
    raw.to_csv(OUT/"leads.csv.gz", index=False, compression=GZIP)
    pd.DataFrame(change).to_csv(OUT/"correction_change.csv.gz", index=False, compression=GZIP)
    paired = score(raw)
    paired.to_csv(OUT/"paired.csv", index=False)
    save(OUT, script=filestamp(__file__), protocol=filestamp(HERE/"PROTOCOL.md"), data=source["hash"], weights=weights,
         windows=len(y), seeds=list(SEEDS), new_native_denoises=0, optimizer_updates=0, new_confirmation_opened=0)
    selected = paired.query('clock=="full" and metric=="mse"')
    print(selected[["arm", "reference", "effect_pct", "reynolds_lo", "reynolds_hi", "candidate_mse",
                    "reference_mse"]].round(6).to_string(index=False), flush=True)


if __name__ == "__main__":
    run()
