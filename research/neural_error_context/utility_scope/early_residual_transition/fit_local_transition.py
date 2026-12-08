"""Diagnose lead-two position and increment estimability on original-file holdouts."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from audit_coverage import write
from block_data import endpoints
from build_relative_source import OUT as FOLDED, encode, fold_draws
from context_data import MOTION
from fit_dynamic import setup
from fit_phase import GZIP, output_rows, points, save, trusted
from fit_relative_probe import STEPS as SELECTOR_STEPS, sample_weights
from fit_shear_transfer import OUT as SCHEDULE, banks, features
from kinematics_data import digest
from prepare_initial_field import moments, profile
from probe_observability import Spatial, optimize, score
from score_phase import pairs

HERE = Path(__file__).resolve().parent
OUT = HERE / "source_probe"
SEED = 42
STAGES = (240, 480)
ARMS = ("position_native", "increment_native", "position_history", "increment_history")
METRICS = ("mse", "dynamic", "mean_field", "first", "early5", "late5", "lag1", "lag4")
SPACE = (1, 2, 3, 4)


@torch.no_grad()
def encode_windows(rows, fields, ends, anchor):
    batches = []
    for idx in np.array_split(np.arange(len(rows)), (len(rows)+47)//48):
        f = {k: v[idx] for k, v in fields.items() if k != "y"}
        h, n = (z[idx].cuda() for z in ends)
        descriptive, _ = features("aligned", f, rows.iloc[idx], anchor)
        batches.append(pd.DataFrame(encode(f["x"], descriptive, n, h)))
    return pd.concat(batches, ignore_index=True)


def fit_selector(root, rows, x, ends, y_train, train, settings, identity):
    file = root / "selector.pt"
    if file.is_file():
        assert trusted(root, "selector.pt")["definition"] == identity
        record = torch.load(file, weights_only=True, map_location="cpu")
        model = nn.Sequential(nn.Linear(len(record["names"]), 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
        model.load_state_dict(record["state"])
        data = torch.from_numpy(x[record["names"]].to_numpy(dtype=np.float32))
        c = model(((data-record["center"])/record["scale"]).tanh()).detach()
        return ends[0] + c[:, :, None, None, None]*(ends[1]-ends[0])

    root.mkdir(exist_ok=True)
    train_set = rows.iloc[train]
    weights = sample_weights(train_set.assign(scale=train_set.domain.map(settings)))
    names = sorted(name for name in x.columns if name.startswith(("shared_", "signed_")))
    z = torch.from_numpy(x[names].to_numpy(dtype=np.float32))
    center, scale = z[train].mean(0), z[train].std(0, unbiased=False).clamp_min(1e-6)
    z = ((z-center)/scale).tanh()
    assert len(names) == 11
    h, n = (end[train] for end in ends)
    diff = n-h
    error = y_train-h
    energy, alignment, basis = (q.mean(SPACE) for q in (diff.square(), error*diff, error.square()))
    denom = (weights*basis).sum().clamp_min(1e-12)

    torch.manual_seed(SEED)
    net = nn.Sequential(nn.Linear(len(names), 16), nn.SiLU(), nn.Linear(16, 1), nn.Sigmoid())
    nn.init.zeros_(net[-2].weight)
    nn.init.zeros_(net[-2].bias)
    opt = torch.optim.AdamW(net.parameters(), lr=.007, weight_decay=.006)
    trace = []
    for step in range(1, SELECTOR_STEPS+1):
        c = net(z[train]).flatten()
        loss = (weights*(basis-2*c*alignment+c.square()*energy)).sum()/denom
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(net.parameters(), 1.)
        opt.step()
        trace.append((step, loss.item(), grad.item()))
    pd.DataFrame(trace, columns=("step", "loss", "gradient")).to_csv(root/"train.csv", index=False)
    torch.save(dict(state=net.state_dict(), center=center, scale=scale, names=names), file)
    save(root, definition=identity, steps=SELECTOR_STEPS, parameters=sum(p.numel() for p in net.parameters()),
         new_native_denoises=0, new_confirmation_opened=0)
    with torch.no_grad():
        c = net(z)
        return ends[0] + c[:, :, None, None, None]*(ends[1]-ends[0])


@torch.no_grad()
def feature_map(rows, fields, ends, base, anchor):
    h, n = ends
    x = fields["x"]
    support, _ = features("aligned", fields, rows, anchor)
    scale = support.scale
    def reduce(v):
        return (F.avg_pool3d(v.cuda(), (1,4,4))/scale).asinh().flatten(1,2)
    shared = torch.cat((reduce(x[:, :, -4:]), reduce(base[:, :, :4])), 1)
    suffix = torch.cat((reduce((n-h)[:, :, :4]), support.support[MOTION].flatten(1,2)), 1)
    native = torch.cat((shared, reduce(fields["native"][:, :, :4]), suffix), 1)
    hist = torch.cat((shared, reduce(h[:, :, :4]), suffix), 1)
    assert torch.equal(native[:, :16], hist[:, :16]) and torch.equal(native[:, 24:], hist[:, 24:])
    return native, hist, scale[:, :, 0]


@torch.no_grad()
def risk_scales(rows, e, train):
    risk = e[train].square().mean(SPACE).cpu().numpy()
    group = rows.iloc[train][["domain", "file"]].assign(risk=risk)
    fixed = group.groupby(["domain", "file"]).risk.mean().groupby(level=0).mean()
    return torch.as_tensor(rows.domain.map(fixed).to_numpy(), dtype=e.dtype, device=e.device)


def projection(increment, difference):
    q = difference-difference.mean(2, keepdim=True)
    z = increment-increment.mean(2, keepdim=True)
    unit = q/q.square().mean(SPACE, keepdim=True).clamp_min(1e-20).sqrt()
    return z-(z*unit).mean(SPACE, keepdim=True)*unit


def lift(field, shape, delta, projected):
    d = torch.zeros_like(shape)
    d[:, :, 1] = field
    if projected:
        d[:, :, 1:] = projection(d[:, :, 1:], delta[:, :, 1:])
    assert not d[:, :, 0].count_nonzero()
    return d


def record(raw, detailed, rows, y, base, field, delta, tag, checkpoint, fold):
    p = base+field
    output_rows(raw, rows, tag, checkpoint, SEED, p, y, base)
    error = y-base
    reductions = {
        "lead2": (error[:, :, 1], field[:, :, 1]),
        "lag1_to_2": (error[:, :, 1]-error[:, :, 0], field[:, :, 1]-field[:, :, 0]),
        "lag1_to_3": (error[:, :, 2]-error[:, :, 1], field[:, :, 2]-field[:, :, 1]),
        "entire": (error, field)}
    keys = ["domain", "panel", "file", "input_sha256"]
    for metric, (e, d) in reductions.items():
        axes = tuple(range(1, e.ndim))
        energy = d.square().mean(axes)
        alignment = (2*e*d).mean(axes)
        original = e.square().mean(axes)
        mse = (e-d).square().mean(axes)
        torch.testing.assert_close(mse, original-alignment+energy, atol=2e-7, rtol=1e-4)
        detailed.append(rows[keys].assign(fold=fold, arm=tag, checkpoint=checkpoint, metric=metric,
                        mse=mse.numpy(), base=original.numpy(), alignment=alignment.numpy(), energy=energy.numpy(),
                        lead2_action=(field[:, :, 1].square().mean((1,2,3))).numpy()))


def fit_group(folder, rows, fields, roster, weights, anchor, fold, schedule, identity, steps):
    folder.mkdir(exist_ok=True)
    train = np.flatnonzero(roster != fold)
    held = np.flatnonzero(roster == fold)
    assert set(rows.file.iloc[train]).isdisjoint(rows.file.iloc[held])
    draw = fold_draws(rows, schedule, roster, fold)[:steps]
    assert not (roster[draw] == fold).any()
    pd.DataFrame(dict(step=np.repeat(np.arange(1,len(draw)+1),8), case=draw.flatten())).to_csv(
        folder/"draws.csv.gz", index=False, compression=GZIP)
    ends = endpoints(rows, fields, anchor, FOLDED/str(fold))
    d = ends[1]-ends[0]
    design = folder/"definition.json"
    write(design, dict(code=digest(Path(__file__)), protocol=digest(HERE/"PROTOCOL.md"),
                      seed=SEED, fold=fold, draws=sha256(draw.tobytes()).hexdigest(),
                      endpoints=digest(FOLDED/str(fold)/"definition.json"),
                      input=identity, fixed_loss=weights))
    sig = digest(design)
    y = fields["y"]
    x_table = encode_windows(rows, fields, ends, anchor)
    selector = fit_selector(folder/"selector_fit", rows, x_table, ends, y[train], train, weights, sig)
    native, history, scale = feature_map(rows, fields, ends, selector, anchor)
    err = (y-selector).cuda()
    w = risk_scales(rows, err, train)
    first_folder = folder/"first_motion"
    optimize(first_folder, native, scale, err[:, :, 0], w, draw, SEED, "first_motion", sig)
    trusted(first_folder, f"step{steps}.pt")
    first_model = Spatial(native.shape[1]).cuda().eval()
    first_model.load_state_dict(torch.load(first_folder/f"step{steps}.pt",weights_only=True,map_location="cpu"))
    first = score(first_model, native, scale)
    curve = profile(moments(rows.iloc[train], (y-selector)[train], first[train]))
    pd.DataFrame(dict(lead=curve.index, coefficient=curve.to_numpy())).to_csv(folder/"scalar_profile.csv",index=False)
    base = selector + first[:, :, None]*torch.as_tensor(curve.to_numpy(), dtype=first.dtype)[None,None,:,None,None]
    e = (y-base).cuda()
    first_chan = (F.avg_pool2d(first.cuda(),4)/scale).asinh()
    native, history = (torch.cat((q, first_chan), 1) for q in (native, history))
    w = risk_scales(rows, e, train)

    local_rows = rows.iloc[held]
    raw, detailed = [], []
    a, yy, diff = base[held], y[held], d[held]
    zero = torch.zeros_like(a)
    directory = {}
    for arm in ARMS:
        name = folder/arm
        x = native if arm.endswith("native") else history
        target = e[:, :, 1] if arm.startswith("position") else e[:, :, 1]-e[:, :, 0]
        optimize(name, x, scale, target, w, draw, SEED, arm, sig)
        directory[arm] = digest(name/"receipt.json")
        for ck in (t for t in STAGES if t <= steps):
            trusted(name, f"step{ck}.pt")
            model = Spatial(x.shape[1]).cuda().eval()
            model.load_state_dict(torch.load(name/f"step{ck}.pt",weights_only=True,map_location="cpu"))
            field = score(model, x[held], scale[held])
            for projected, label in ((False,"raw"),(True,"projected")):
                alt = lift(field, a, diff, projected)
                record(raw, detailed, local_rows, yy, a, alt, diff, f"{arm}_{label}", ck, fold)
    for ck in (t for t in STAGES if t <= steps):
        record(raw, detailed, local_rows, yy, a, zero, diff, "incumbent", ck, fold)
        record(raw, detailed, local_rows, yy, a, selector[held]-a, diff, "selector_before_first", ck, fold)
        for tag, best in (("oracle_position", yy[:, :, 1]-a[:, :, 1]),
                          ("oracle_increment", (yy-a).diff(dim=2)[:, :, 0])):
            for projected, label in ((False,"raw"),(True,"projected")):
                alt = lift(best, a, diff, projected)
                record(raw, detailed, local_rows, yy, a, alt, diff, f"{tag}_{label}", ck, fold)
    leader = pd.DataFrame(raw).assign(fold=fold)
    leader.to_csv(folder/"physical_leads.csv.gz", index=False, compression=GZIP)
    terms = pd.concat(detailed, ignore_index=True)
    terms.to_csv(folder/"terms.csv.gz", index=False, compression=GZIP)
    save(folder, design=sig, fits=directory, first=digest(first_folder/"receipt.json"),
         selector=digest(folder/"selector_fit"/"receipt.json"), updates=SELECTOR_STEPS+(1+len(ARMS))*steps,
         held_cases=len(held), first_and_selector_exclude_held_group=True,
         new_native_denoises=0, new_confirmation_opened=0)
    print(f"held fold {fold} with {len(held)} windows through {steps} steps", flush=True)


def summarize(folder, folds):
    raw, terms = [], []
    for j in folds:
        run = folder/str(j)
        for name, acc in (("physical_leads.csv.gz",raw),("terms.csv.gz",terms)):
            trusted(run,name)
            acc.append(pd.read_csv(run/name, low_memory=False))
    a, t = pd.concat(raw,ignore_index=True), pd.concat(terms,ignore_index=True)
    assert a.groupby("file").fold.nunique().eq(1).all()
    metrics = ["domain","panel","checkpoint","fold","arm","file"]
    window = points(a).merge(a[["file","fold"]].drop_duplicates(), on="file", validate="many_to_one")
    q = window.groupby(metrics)[list(METRICS)].mean()
    j = t.groupby([*metrics,"metric"])[["mse","base","alignment","energy"]].mean().reset_index()
    j.to_csv(folder/"file_terms.csv.gz",index=False,compression=GZIP)
    curves = a.groupby([*metrics,"lead"]).mse.mean().groupby(level=["domain","panel","checkpoint","arm","lead"]).mean()
    curves.rename("mse").reset_index().to_csv(folder/"curves.csv",index=False)
    j = j.pivot(index=metrics,columns="metric", values="mse").drop(columns="entire")
    q = q.join(j)
    q.reset_index().to_csv(folder/"files.csv.gz",index=False,compression=GZIP)
    rng, stats = np.random.default_rng(662510), []
    for k, z in q.reset_index().groupby(metrics[:3]):
        r = z.set_index(["arm","file"])
        arm_rows = r.index.get_level_values("arm").unique()
        contrasts = [(v,"incumbent") for v in arm_rows if v!="incumbent"]
        contrasts.extend((f"{a}_projected",f"{a}_raw") for a in ARMS)
        contrasts.extend((f"{target}_native_{state}", f"{target}_history_{state}")
                         for target in ("position","increment") for state in ("raw","projected"))
        for s,h in contrasts:
            x, y = (r.xs(f,level="arm") for f in (s,h))
            assert x.index.equals(y.index)
            for metric in [*METRICS,"lead2","lag1_to_2","lag1_to_3"]:
                z = pairs(x,y,metric,rng)
                if z:
                    stats.append(dict(zip(metrics[:3],k),arm=s,reference=h,metric=metric,**z))
    result = pd.DataFrame(stats)
    result.to_csv(folder/"paired.csv",index=False)
    save(folder, code=digest(Path(__file__)), folds={q:digest(folder/str(q)/"receipt.json") for q in folds},
         new_native_denoises=0,new_confirmation_opened=0)
    kept = result.query('checkpoint==480 and reference=="incumbent" and metric in ["lead2","lag1_to_2","mse"]')
    print(kept[kept.arm.isin(["position_native_raw","increment_native_raw","position_native_projected","increment_native_projected"])][
        ["domain","panel","arm","metric","effect_pct","group_lo","group_hi"]].round(3).to_string(index=False),flush=True)


def run(folds, steps, folder):
    _, rows, fields, _, anchor, _, identity = banks()
    trusted(FOLDED, "folds.csv.gz")
    r = pd.read_csv(FOLDED/"folds.csv.gz")
    assert rows.input_sha256.tolist()==r.input_sha256.tolist() and rows.target_sha256.tolist()==r.target_sha256.tolist()
    assert len(rows)==1305 and r.groupby("file").fold.nunique().eq(1).all()
    source = SCHEDULE/str(SEED)
    trusted(source,"draws.csv.gz")
    schedule = pd.read_csv(source/"draws.csv.gz").source_index.to_numpy().reshape(-1,8)
    folder.mkdir(exist_ok=True)
    base_risk = (fields["y"]-fields[anchor]).square().mean(SPACE).numpy()
    for j in folds:
        training = rows.assign(risk=base_risk).loc[r.fold.ne(j)]
        weight = training.groupby(["domain","file"]).risk.mean().groupby(level=0).mean().to_dict()
        fit_group(folder/str(j), rows, fields, r.fold.to_numpy(), weight, anchor, j, schedule, identity, steps)
    summarize(folder, folds)


if __name__ == "__main__":
    parse = argparse.ArgumentParser(description=__doc__)
    parse.add_argument("--output",type=Path,default=OUT)
    parse.add_argument("--folds",type=int,nargs="+",choices=(0,1,2),default=[0,1,2])
    parse.add_argument("--steps",type=int,choices=STAGES,default=480)
    args = parse.parse_args()
    setup()
    run(args.folds, args.steps, args.output)
