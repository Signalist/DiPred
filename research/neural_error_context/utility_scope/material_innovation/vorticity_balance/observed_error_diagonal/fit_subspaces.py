"""Train matched velocity heads with disjoint forecast-difference output spaces."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from diagonal_model import ARMS, DiagonalCorrection, prepare
from episode_model import UNIT
from fit_conditioned import monitored_loss
from fit_diagonal_correction import AUX, ROOT, SHELF, aux
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_predictor_span import project
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from train_prefix import configure

OUT = ROOT / "subspaces"
MODES = ("span_trained", "orthogonal_trained")


class ProjectedCorrection(DiagonalCorrection):
    def forward(self, pack, i, mode):
        _, d, state = super().forward(pack, i, ARMS[3])
        data = pack.original.base.fine.data
        outside = project(d, data.direction[i], data.native[i]-data.centers[i, 1])
        delta = outside if mode == "orthogonal_trained" else d-outside
        return issued(pack.original, i)+delta, delta, state


@torch.inference_mode()
def predict(model, pack, mode):
    crops = [model(pack, i, mode)[:2] for i in torch.arange(len(pack), device=pack.keys.device).split(8)]
    return tuple(torch.cat(p) for p in zip(*crops))


def fit(path, pack, y, mode, order, validation, digest):
    if (path / "receipt.json").exists():
        assert verify(path)["definition"] == digest
        return
    path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    model = ProjectedCorrection().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    train, dev = [], []
    start = perf_counter()
    for step, ids in enumerate(order, 1):
        i = torch.as_tensor(ids, device=y.device)
        field, update, state = model(pack, i, mode)
        loss = monitored_loss(field, y[i])
        opt.zero_grad(set_to_none=True)
        (loss[0]/UNIT**2).backward()
        norm = nn.utils.clip_grad_norm_(model.parameters(), .8)
        feature = model.query[0].weight.grad.norm()
        head = model.decode[-1].weight.grad.norm()
        if step == 1:
            assert torch.equal(field, issued(pack.original, i)) and head > 0
        if step == 2:
            assert feature > 0
        opt.step()
        values = (*loss, update.square().mean(), state.var(unbiased=False), norm, feature, head)
        train.append([step, perf_counter()-start, *torch.stack(values).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(model.state_dict(), path / f"step{step}.pt")
        if step % 48 == 0:
            for panel, inputs, _ in validation:
                values = predict(model, inputs, mode)[0]
                loss = (values-panel.data["y"]).square().mean((1, 3, 4)).cpu().numpy()
                m = pd.DataFrame(loss).groupby(panel.data["rows"].file.to_numpy()).mean().mean()
                dev.append([step, panel.scope, m.mean(), m.iloc[1:].mean(), m.iloc[0], m.iloc[-5:].mean()])
    trace = pd.DataFrame(train, columns=("step", "seconds", "mse", "first", "early5", "late5", "update_energy",
                                         "state_variance", "gradient", "query_grad", "head_grad"))
    assert np.isfinite(trace).all().all()
    trace.to_csv(path / "train.csv", index=False)
    pd.DataFrame(dev, columns=("step", "scope", "mse", "mse_2_20", "first", "late5")).to_csv(
        path / "validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=digest, updates=len(order), seed=42, mode=mode,
                 examples=sum(map(len, order)), distinct_windows=len(pack),
                 parameters=sum(p.numel() for p in model.parameters()),
                 new_native_denoises=0, new_confirmation_opened=0)


def load(path, step):
    file = path / f"step{step}.pt"
    assert sha_file(file) == read_json(path / "receipt.json")["products"][file.name]
    model = ProjectedCorrection().cuda().eval()
    model.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
    return model


def axes(item):
    u = item.base.fine.data
    return torch.stack((u.direction, u.native-u.centers[:, 1]), dim=1)


@torch.no_grad()
def calibrate(item, y, meta):
    ids = torch.arange(len(item), device=y.device)
    residual = (y-issued(item, ids)).double()
    fields = axes(item).double()
    ratios = 1/meta.groupby(["medium", "rate", "file"]).file.transform("size").to_numpy()
    weights = fields.new_tensor(ratios)
    output = {}
    for rate in (1, 2):
        use = item.base.fine.data.rates == rate
        chart, r, w = fields[use], residual[use], weights[use]
        gram = torch.einsum("n,nacthw,nbcthw->tab", w, chart, chart)
        rhs = torch.einsum("n,nacthw,ncthw->ta", w, chart, r)
        eye = torch.eye(2, dtype=chart.dtype, device=y.device)
        diagonal = gram.diagonal(dim1=-2, dim2=-1).mean(-1).clamp_min(1e-12)
        output[rate] = torch.linalg.solve(gram+.001*diagonal[:, None, None]*eye, rhs)
    return output


def run():
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage, reference, experts, auxiliary = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    OUT.mkdir(exist_ok=True)
    setup = OUT / "definition.json"
    definition = dict(reuse=sha_file(SHELF / "42" / "receipt.json"), source=bank.provenance,
                      code=sha_file(Path(__file__)), protocol=sha_file(ROOT / "SUBSPACE.md"),
                      seed=42, arms=list(MODES), steps=list(STEPS))
    if not setup.exists():
        write(setup, definition)
    assert read_json(setup) == definition
    raw, signed, fits = [], [], {}
    for fold in range(len(FOLDS)):
        item, y, order, held = batches(bank, archive, fold, coverage, reference, experts)
        prefix = aux(fold, auxiliary)
        data = prepare(item, prefix)
        evals = [(p, prepare(q, prefix), ref) for p, q, ref in held]
        _, source = training_metadata(bank, fold)
        coef = calibrate(item, y, source)
        write(OUT / f"source_linear_{fold}.json", {str(k): v.tolist() for k, v in coef.items()})
        for panel, pack, point in evals:
            use = pack.original.base.fine.data.rates.tolist()
            weights = torch.stack([coef[int(rate)] for rate in use]).to(point)
            addition = torch.einsum("nta,nacthw->ncthw", weights, axes(pack.original))
            records(raw, panel, fold, "linear_span", 0, 42, (point+addition).cpu())
            diagnostics(signed, panel, "linear_span", fold, panel.data["y"]-point, addition)
        for mode in MODES:
            loc = OUT / str(fold) / mode
            fit(loc, data, y, mode, order, evals, sha_file(setup))
            fits[f"{fold}/{mode}"] = sha_file(loc / "receipt.json")
            for step in STEPS:
                predictor = load(loc, step)
                for panel, pack, base in evals:
                    field, update = predict(predictor, pack, mode)
                    records(raw, panel, fold, mode, step, 42, field.cpu())
                    if step == STEPS[-1]:
                        diagnostics(signed, panel, mode, fold, panel.data["y"]-base, update)
            print(f"fold {fold} {mode} complete", flush=True)
    with_columns(pd.DataFrame(raw)).to_csv(OUT / "physical_leads.csv.gz", index=False, compression=GZIP)
    pd.concat(signed, ignore_index=True).to_csv(OUT / "signed_leads.csv.gz", index=False, compression=GZIP)
    save_receipt(OUT, "receipt.json", definition=sha_file(setup), fits=fits, updates=480*len(fits),
                 new_native_denoises=0, new_confirmation_opened=0)


if __name__ == "__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
