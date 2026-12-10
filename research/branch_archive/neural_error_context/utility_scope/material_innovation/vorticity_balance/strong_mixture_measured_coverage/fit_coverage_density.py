"""Fit a controlled density-by-context experiment on matched original-file draws."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from capture_density import CACHE_RECORD
from data_band import MatchedWindows
from density_inputs import CoverageSource
from density_model import ARMS, DENSITIES, CoverageModel, combine, predict, prepare
from episode_model import UNIT
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_dynamics import measure
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from intersection import defect
from prepare_density import TARGET
from ridge_data import FOLDS
from run_innovations import read_json
from score_external import GZIP
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"fits"


def make_schedules(registered, added, schedule, seed):
    choices = {}
    start = len(registered)
    for file, p in added.assign(pos=np.arange(len(added))+start).groupby("file"):
        pairs = [q.sort_values("rate").pos.tolist() for _,q in p.groupby("boundary")]
        assert all(len(path)==2 for path in pairs)
        choices[file] = pairs
    plan = pd.concat((registered, added), ignore_index=True)
    rng = np.random.default_rng(seed+16339)
    order = {name: [] for name in DENSITIES}
    stable = ["file", "group", "medium", "rate"]
    assignments = []
    for step, batch in enumerate(schedule, 1):
        rows = registered.iloc[batch]
        possible = []
        for j in range(0, len(batch), 2):
            first, second = rows.iloc[j:j+2].to_dict("records")
            assert first["file"] == second["file"] and first["rate"] == 1 and second["rate"] == 2
            if first["medium"] == "measured" and first["file"] in choices:
                possible.append((j, first["file"]))
        replacement = batch.copy()
        if possible:
            at, filename = possible[rng.integers(len(possible))]
            slots = choices[filename]
            replacement[at:at+2] = slots[rng.integers(len(slots))]
        assert rows[stable].to_dict("records") == plan.iloc[replacement][stable].to_dict("records")
        numeric = rows.medium.eq("numerical").to_numpy()
        assert np.array_equal(np.asarray(batch)[numeric], np.asarray(replacement)[numeric])
        order["sparse"].append(batch)
        order["dense"].append(replacement)
        for j, (a, b) in enumerate(zip(batch,replacement)):
            meta = registered.iloc[a]
            assignments.append(dict(step=step, slot=j, file=meta.file, group=meta.group, medium=meta.medium,
                                    rate=meta.rate, sparse_index=a, dense_index=b,
                                    sparse_boundary=meta.boundary, dense_boundary=plan.iloc[b].boundary))
    return order, pd.DataFrame(assignments)


def normalized_weights(meta, all_meta, p, y):
    source = meta.assign(mse=(y-p).square().mean((1,2,3,4)).detach().cpu().numpy())
    strata = ["medium", "rate"]
    means = source.groupby(strata+["file"]).mse.mean().groupby(level=strata).mean()
    assert means.size == 4 and means.min()>0
    raw = (1/means).reindex(pd.MultiIndex.from_frame(all_meta[strata])).to_numpy()
    # The sparse cohort fixes the scale for both arms.
    return p.new_tensor(raw/raw[:len(meta)].mean()), means


def fit(path, data, truth, norm, order, evaluate, arm, seed, identity):
    if path and (path/"receipt.json").exists():
        assert verify(path)["definition"] == identity
        return
    if path:
        path.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    model = CoverageModel().cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.00065, weight_decay=.001)
    training, validation = [], []
    start = perf_counter()
    for step, batch in enumerate(order, 1):
        ids = torch.as_tensor(batch, device=truth.device)
        physical, velocity, state = model(data, ids, arm)
        error = (physical-truth[ids]).square()
        risk = (error.mean(dim=(1,2,3,4))*norm[ids]).mean()/UNIT**2
        optimizer.zero_grad(set_to_none=True)
        risk.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), .8)
        terminal = model.decode[-1].weight.grad.norm()
        query = model.query[0].weight.grad.norm()
        support = model.value[0].weight.grad[:, -4:].norm()
        if step == 1:
            assert torch.equal(physical, data.anchor[ids]) and terminal > 0
        if step == 2:
            assert query > 0 and bool(support > 0) == (arm != "direct")
        optimizer.step()
        moment = (risk, error.mean(), error[:,:,0].mean(), error[:,:,:5].mean(), error[:,:,-5:].mean(),
                  velocity.square().mean(), state.var(unbiased=False), grad, terminal, query, support)
        training.append([step, perf_counter()-start, *torch.stack(moment).detach().cpu().tolist()])
        if path and step in STEPS:
            torch.save(model.state_dict(), path/f"step{step}.pt")
        if path and step % 48 == 0:
            for panel, item, _ in evaluate:
                point, update = predict(model, item, arm)
                max_dot = defect(update, item.axes)[1]
                assert max_dot < 2e-7
                validation.append([step, panel.scope, *measure(panel, point), max_dot])
    names = ("step", "seconds", "weighted_loss", "mse", "first", "early5", "late5", "update_power",
             "state_variance", "grad_norm", "readout_grad", "query_grad", "signed_grad")
    table = pd.DataFrame(training, columns=names)
    assert np.isfinite(table).all().all()
    if not path:
        print(f"{arm}: exact anchor and nonzero query gradient after first update", flush=True)
        return
    table.to_csv(path/"train.csv", index=False)
    cols = ("step", "scope", "mse", "mse_2_20", "first", "early5", "late5", "max_orthogonal_defect")
    pd.DataFrame(validation, columns=cols).to_csv(path/"validation.csv", index=False)
    save_receipt(path, "receipt.json", definition=identity, arm=arm, seed=seed, updates=len(order),
                 examples=sum(map(len,order)), distinct_windows=len({i for b in order for i in b}),
                 parameters=sum(v.numel() for v in model.parameters()), new_native_denoises=0,
                 new_confirmation_opened=0)


def load(path, step):
    weight = path/f"step{step}.pt"
    assert sha_file(weight) == read_json(path/"receipt.json")["products"][weight.name]
    out = CoverageModel().cuda().eval()
    out.load_state_dict(torch.load(weight,map_location="cpu",weights_only=True))
    return out


def run(seed, smoke):
    bank, archive = MatchedWindows(), HiddenArchive()
    density = CoverageSource(with_targets=True)
    coverage, basis, experts, aux = map(verify, (COVERAGE, BASIS, EXPERTS, AUX))
    anchors = verify(ROOT/"anchors")
    bound = pd.read_csv(ROOT/"anchors/anchor_manifest.csv")
    out = OUT/str(seed)
    entry = out/"definition.json"
    names = ("PROTOCOL.md", Path(__file__).name, "density_model.py", "density_inputs.py")
    identity = dict(code={k: sha_file(ROOT/k) for k in names}, existing_data=bank.provenance,
                    added_targets=sha_file(TARGET), added_cache=sha_file(CACHE_RECORD/"receipt.json"),
                    issued=sha_file(ROOT/"anchors/receipt.json"), prior=sha_file(RECORD/"receipt.json"),
                    aux=sha_file(AUX/"receipt.json"), sources=sha_file(COVERAGE/"receipt.json"),
                    weights=sha_file(EXPERTS/"receipt.json"), seed=seed, arms=list(ARMS), steps=list(STEPS))
    assert anchors["code"] == sha_file(ROOT/"density_inputs.py")
    if not smoke:
        out.mkdir(parents=True, exist_ok=True)
        if not entry.exists():
            write(entry, identity)
        assert read_json(entry) == identity
    raw, signed, schedule, scales, stamps = [], [], [], [], {}
    for fold in range(len(FOLDS)):
        source, y, program, held = batches(bank, archive, fold, coverage, basis, experts, held=not smoke)
        x, meta = training_metadata(bank, fold)
        d, p_new, x_new, meta_new, indices, roster, old_measured = density.added(bank, fold)
        assert roster.equals(meta)
        expected_anchors = bound[bound.fold.eq(fold)].reset_index(drop=True)
        assert expected_anchors.registration_index.tolist() == list(indices)
        assert expected_anchors.anchor_sha256.tolist() == tensor_keys(p_new)
        p = issued(source,torch.arange(len(y),device=y.device))
        m = meta.medium.eq("measured").to_numpy()
        difference = old_measured-p[m]
        mixture_rms = float(difference.square().mean((1,2,3,4)).sqrt().max())
        assert mixture_rms < 3e-6 and difference.abs().max() < 3e-5, mixture_rms
        model = auxiliary(fold, aux)
        old = prepare(source, p, x, model)
        expanded = combine(old, prepare(d, p_new, x_new, model))
        actual = torch.cat((y, density.target[indices]))
        group = pd.concat((meta,meta_new), ignore_index=True)
        normalization, fixed = normalized_weights(meta, group, p, y)
        pairs, roster = make_schedules(meta, meta_new, program, seed+fold)
        schedule.append(roster.assign(fold=fold))
        scales.append(fixed.rename("anchor_mse").reset_index().assign(fold=fold))
        print(f"fold {fold} mixture max RMS {mixture_rms:.3g}; "
              f"{roster.sparse_index.ne(roster.dense_index).sum()} replacements",
              flush=True)
        if smoke:
            for arm in ARMS:
                fit(None, expanded, actual, normalization, pairs["dense"][:5], [], arm, seed, None)
            return
        evaluation = [(panel, prepare(legal, point, panel.data["x"],model), point) for panel,legal,point in held]
        for panel,_,point in evaluation:
            records(raw, panel, fold,"issued_experts",0,seed,point.cpu())
        for kind in DENSITIES:
            for arm in ARMS:
                path = out/str(fold)/kind/arm
                fit(path, expanded, actual, normalization, pairs[kind], evaluation, arm, seed, sha_file(entry))
                label = f"{kind}_{arm}"
                stamps[f"{fold}/{kind}/{arm}"] = sha_file(path/"receipt.json")
                for step in STEPS:
                    trained = load(path,step)
                    for panel,item,point in evaluation:
                        output, delta = predict(trained,item,arm)
                        records(raw,panel,fold,label,step,seed,output.cpu())
                        if step == STEPS[-1]:
                            diagnostics(signed,panel,label,fold,panel.data["y"]-point,delta)
                print(f"fold {fold} {label} seed {seed} complete", flush=True)
    values = with_columns(pd.DataFrame(raw))
    key = ["scope","fold","file","rate","boundary","seed","checkpoint","arm"]
    assert not values.duplicated(key+["lead"]).any() and values.groupby(key).lead.nunique().eq(20).all()
    values.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(signed,ignore_index=True).assign(seed=seed,checkpoint=480).to_csv(
        out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(schedule,ignore_index=True).to_csv(out/"schedule.csv.gz",index=False,compression=GZIP)
    pd.concat(scales,ignore_index=True).to_csv(out/"source_scales.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(entry),fits=stamps,updates=len(stamps)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--smoke",action="store_true")
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    args = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(args.seed,args.smoke)
