"""Fit source-only, matched local vector probes and score held physical forecasts."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from boundary_data import HALF, load_fold
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from gradient_features import ARMS, axes, detail, energy_match, make_features, physical_inputs, project, restore
from hidden_resolution import block_mean, grow
from innovation_assay import long_rows, measures
from issue_boundary import prepare
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp
from train_fresh_state import CACHE

HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / "hidden_boundary_task"
OUT = HERE / "probe"
SOURCE = PREVIOUS / "numerical_source"
TRANSFER = PREVIOUS / "numerical_transfer"
RIDGE = .02
MATCHED = ("gradient_unsigned", "gradient_rolled", "gradient_motion")


def prepare_numeric(record, anchor, fold):
    packet = dict(observed=record["x"], native=record["b"], history=record["h"],
                  hidden=anchor, rate=torch.tensor([p["rate"] for p in record["rows"]]))
    condition, _, aux = prepare(packet, HALF / str(fold) / "auxiliary" / "outer")
    return physical_inputs({**condition, "rows": record["rows"]}, aux)


def chunks(view, size=12):
    names = view["rows"]
    for start in range(0, len(names), size):
        idx = slice(start, start+size)
        yield idx, dict({k: view[k][idx] for k in ("x", "b", "h", "hidden")}, rows=names[idx])


def archive(note, file_key, hash_key):
    path = CACHE / note[file_key]
    if filestamp(path) != note[hash_key]:
        raise ValueError(f"Archive hash mismatch for {path}")
    return path


def terms(physical, truth, w, all_terms):
    anchor = physical[0]
    residual = detail(truth.cuda() - anchor)
    for arm in ARMS:
        f, frame = make_features(physical, arm)
        # The model output lives in the same mean-free Cartesian subspace as the target.
        # Projecting the target alone would omit that constraint from the normal equations.
        c = f.shape[1]
        bases = torch.stack((torch.cat((f, torch.zeros_like(f)), 1),
                             torch.cat((torch.zeros_like(f), f), 1)), 1)
        # Map each scalar basis to its physical velocity vector, then remove its tile mean.
        fx = torch.cat((frame[:, :1], -frame[:, 1:]), 1)
        fy = torch.cat((frame[:, 1:], frame[:, :1]), 1)
        projected = torch.stack((bases[:, 0]*fx[:, :1] + bases[:, 1]*fx[:, 1:],
                                 bases[:, 0]*fy[:, :1] + bases[:, 1]*fy[:, 1:]), 1)
        n, _, d, t, rows, cols = projected.shape
        flat = projected.flatten(0, 1)
        flat -= block_mean(flat)
        weighted = flat.reshape(n, 2, d, t, rows, cols) * w[:, None, None, None, None, None]
        A = weighted.transpose(1, 2).reshape(n, d, -1)
        b = (residual * w[:, None, None, None, None]).reshape(n, -1, 1)
        gram = (A @ A.transpose(1, 2)).sum(0).double()
        rhs = (A @ b).sum(0).flatten().double()
        if arm not in all_terms:
            all_terms[arm] = (torch.zeros_like(gram), torch.zeros_like(rhs))
        old_gram, old_rhs = all_terms[arm]
        old_gram.add_(gram)
        old_rhs.add_(rhs)


def weights(meta):
    f = pd.DataFrame(meta).file
    each = 1 / (f.groupby(f).transform("size") * f.nunique())
    return torch.from_numpy(each.to_numpy(dtype=np.float32)).cuda().sqrt()


def fit(measured, numeric, target, fold):
    mf, my, ma = measured
    acc = {}
    for record, y, aux in ((mf, my, ma), (numeric, target, None)):
        w = weights(record["rows"])
        for idx, block in chunks(record):
            if aux is None:
                ready = prepare_numeric(block, block["hidden"], fold)
            else:
                ready = physical_inputs(block, {k: v[idx] for k, v in aux.items()})
            terms(ready, y[idx], w[idx], acc)
    coef = {}
    for arm, (gram, rhs) in acc.items():
        ridge = RIDGE * gram.diag().mean()
        solution = torch.linalg.solve(gram + ridge * torch.eye(len(gram), device=gram.device), rhs)
        coef[arm] = solution.float().reshape(2, -1).cpu()
    return coef


def apply(ready, coefficients):
    base = ready[0]
    delta = {}
    for arm, fix in coefficients.items():
        f, axis = make_features(ready, arm)
        out = torch.einsum("dc,ncthw->ndthw", fix.to(f), f)
        out = restore(out, axis)
        delta[arm] = grow(out-block_mean(out), 2)
    answer = {arm: (base + d).cpu() for arm, d in delta.items()}
    for arm in MATCHED:
        scaled = energy_match(delta[arm], delta["gradient_signed"])
        a = scaled.square().mean((1, 3, 4))
        b = delta["gradient_signed"].square().mean((1, 3, 4))
        torch.testing.assert_close(a, b, atol=2e-10, rtol=3e-6)
        answer[arm+"_matched"] = (base + scaled).cpu()
    return answer, ready[-1].float().mean((1, 2, 3, 4)).cpu()


def point_scores(fields, y, anchor, forecasts, scope, fold):
    mask = torch.ones_like(y[:, :1])
    meta = pd.DataFrame(fields["rows"])
    out = []
    for arm, p in forecasts.items():
        out.append(long_rows(meta, 42, scope, arm, measures(y, p, mask, anchor, p-anchor)))
    return pd.concat(out, ignore_index=True).assign(fold=fold)


def summary(raw):
    a = raw.assign(first=raw.mse.where(raw.lead.eq(1)), early5=raw.mse.where(raw.lead.le(5)),
                   late5=raw.mse.where(raw.lead.ge(16)))
    out, risks = [], []
    routes = [(v, "reference") for v in ARMS]
    routes.extend(("gradient_signed", v) for v in (*MATCHED, "cartesian_signed", "mixed_detail",
                  "measured_detail", "native", "history", "simple_refit"))
    routes.extend(("gradient_signed", v+"_matched") for v in MATCHED)
    routes.append(("cartesian_signed", "cartesian_unsigned"))
    routes.append(("gradient_unsigned", "cartesian_unsigned"))
    for scope, df in a.groupby("scope"):
        full = files(df, ["arm"], [*METRICS, "energy", "alignment", "utility"])
        risks.append(full.groupby("arm").mean().reset_index().assign(scope=scope))
        for metric in METRICS[:-1]:
            z = full[metric].unstack("arm")
            for left, right in routes:
                if left in z and right in z:
                    out.append(dict(scope=scope, metric=metric, arm=left, reference=right,
                                    **boot(z[[left, right]], gain)))
    return pd.DataFrame(out), pd.concat(risks, ignore_index=True)


def run():
    setup()
    torch.set_num_threads(4)
    OUT.mkdir(parents=True, exist_ok=True)
    registry_note = trusted(SOURCE, "files.csv")
    previous = trusted(TRANSFER, "registration.csv")
    path = archive(previous, "packet_file", "packet_sha256")
    y_path = archive(previous, "targets_file", "targets_sha256")
    packets = torch.load(path, map_location="cpu", weights_only=True)
    registry = pd.read_csv(SOURCE / "files.csv")
    saved, geometry, bindings = [], [], []
    for row in registry.itertuples(index=False):
        fold = int(row.fold)
        p = archive(row._asdict(), "file", "data")
        t = archive(row._asdict(), "targets", "label_sha256")
        numeric = torch.load(p, map_location="cpu", weights_only=True)
        target = torch.load(t, map_location="cpu", weights_only=True)
        measured, binding = load_fold(fold)
        bindings.append(binding["reference_binding"])
        # Round-trip check on real observed vector fields before fitting.
        sample = measured["fitting"][0]["x"][:2].cuda()
        flow, _, _ = axes(sample)
        sample = detail(sample)
        torch.testing.assert_close(restore(project(sample, flow), flow), sample, atol=8e-8, rtol=2e-6)
        model = fit(measured["fitting"], numeric, target, fold)
        folder = OUT / str(fold)
        folder.mkdir(exist_ok=True)
        torch.save(model, folder / "probe.pt")
        held, _, aux = measured["held"]
        observed = {("measured_original", fold): (held, held["hidden"], aux)}
        for tag, f in packets.items():
            j, scope = tag.split("/")
            if int(j) == fold:
                observed[(scope, fold)] = ({**f, "hidden": f["direct"]}, f["direct"], None)
        probe = {}
        for (scope, _), (p, reference, a) in observed.items():
            geo = []
            splits = []
            for idx, block in chunks(p):
                if a is None:
                    features = prepare_numeric(block, reference[idx], fold)
                else:
                    features = physical_inputs(block, {k: v[idx] for k, v in a.items()})
                predicted, fallback = apply(features, model)
                splits.append(predicted)
                geo.append(fallback)
            point = {arm: torch.cat([z[arm] for z in splits]) for arm in splits[0]}
            probe[scope] = point
            meta = pd.DataFrame(p["rows"])[["file", "group", "boundary", "rate"]]
            geometry.append(meta.assign(scope=scope, fold=fold, fallback=torch.cat(geo).numpy()))
        saved_path = CACHE / f"gradient-frame-probe-issued-{fold}.pt"
        torch.save(probe, saved_path)
        saved.append(dict(fold=fold, issue=saved_path.name, issue_sha256=filestamp(saved_path),
                          measured_source=len(measured["fitting"][1]), numerical_source=len(target),
                          parameter_slots=int(next(iter(model.values())).numel())))
        del numeric, target
        print("Issued all five development panels for fold", fold, flush=True)
    pd.DataFrame(saved).to_csv(OUT / "issue.csv", index=False)
    pd.concat(geometry, ignore_index=True).to_csv(OUT / "fallback.csv", index=False)
    # Seal all predictions before opening the held numerical labels.
    targets = torch.load(y_path, map_location="cpu", weights_only=True)
    old = PREVIOUS / "numerical_refit"
    prior = trusted(old, "physical_leads.csv.gz")
    historic = pd.read_csv(old / "physical_leads.csv.gz", low_memory=False).query(
        'checkpoint==384 and arm in ["mixed_detail","measured_only_transfer","simple_refit"]'
    ).replace({"measured_only_transfer":"measured_detail"})
    scores = []
    for row in saved:
        fold = row["fold"]
        issued = torch.load(archive(row, "issue", "issue_sha256"), map_location="cpu", weights_only=True)
        measured, _ = load_fold(fold)
        obs, truth, _ = measured["held"]
        for scope, proposals in issued.items():
            if scope == "measured_original":
                p, y, anchor = obs, truth, obs["hidden"]
            else:
                key = f"{fold}/{scope}"
                p, y = packets[key], targets[key]
                anchor = p["direct"]
            refs = {"reference": anchor, "native": p["b"], "history": p["h"]}
            scores.append(point_scores(p, y, anchor, {**refs, **proposals}, scope, fold))
    measured_detail = PREVIOUS / "resolution_fit"
    trusted(measured_detail, "physical_leads.csv.gz")
    actual = pd.read_csv(measured_detail / "physical_leads.csv.gz", low_memory=False).query(
        'checkpoint==384 and role=="held" and arm=="detail_signed"'
    ).assign(scope="measured_original", arm="measured_detail")
    lines = pd.concat([*scores, historic.query('scope!="measured_original" or arm!="measured_detail"'), actual],
                      ignore_index=True)
    if lines.duplicated(["scope", "file", "boundary", "rate", "fold", "arm", "lead"]).any():
        raise ValueError("Duplicated scored trajectory window")
    lines.to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    paired, physical = summary(lines)
    paired.to_csv(OUT / "paired.csv", index=False)
    physical.to_csv(OUT / "absolute.csv", index=False)
    for row in saved:
        save(OUT / str(row["fold"]), **row)
    save(OUT, code=filestamp(__file__), features=filestamp(HERE / "gradient_features.py"),
         protocol=filestamp(HERE / "PROTOCOL.md"), origin=registry_note["protocol"],
         source=filestamp(SOURCE / "receipt.json"), measured_source_bindings=bindings,
         numeric_packet=previous["packet_sha256"], numeric_target=previous["targets_sha256"],
         previous_mixed=prior["products"]["physical_leads.csv.gz"], ridge=RIDGE,
         leads_per_window=20, new_native_denoises=0, new_confirmation_opened=0)
    print(paired.query('metric=="mse" and arm=="gradient_signed"')[
        ["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    with torch.inference_mode():
        run()
