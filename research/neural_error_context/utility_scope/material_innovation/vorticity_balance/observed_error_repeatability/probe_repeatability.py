"""Read observed residual agreement and test its ability to calibrate a frozen correction."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from episode_data import Support
from excitation_data import LOAD_FIELDS, catalog, indices, partition
from fit_excitation_coverage import OUT as COVERAGE, extended, pick, prep
from fit_excitation_time_factor import REPLAY, load_endpoints
from fit_fixed_coverage_state import OUT as STATE
from fit_operator import predict
from fit_orthogonal_confidence import anchors
from fit_signed_state import inputs, readouts
from local_context_operator import CUTS
from regime_data import CENTER, HISTORY, SCALE, moments, rms, space, spread, tiled
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "probe"
ARMS = ("clock", "query", "power", "aligned", "flipped", "shifted")
PANEL_NAMES = ("original_endpoints", "original_middle", "broader_middle", "broader_endpoints")
SEED = 42
RIDGE = 0.03


@torch.no_grad()
def load_panels():
    panels, encoded, identity = prep()
    end, replay = load_endpoints()
    receipt = read_json(REPLAY / "issue.json")
    # load_endpoints has already verified this archive and its indices.
    x = torch.load(CACHE / receipt["file"], map_location="cpu", weights_only=False)["x"].cuda()
    e = dict(end, x=x, h=end["refs"][HISTORY].cuda(), b=end["refs"]["native"].cuda())
    return (*panels, e), (*encoded, end), dict(coverage=identity, replay=replay)


def metadata_sign(rows, cuts, panel):
    """Stable, independent signs retain each support segment's local amplitude."""
    signs = []
    for r in rows.itertuples(index=False):
        name = getattr(r, "actual_file", r.file)
        key = f"observed-error-placebo/{name}/{r.boundary}/{r.rate}".encode()
        bytes_ = hashlib.shake_256(key).digest(cuts * 4)
        packed = np.frombuffer(bytes_, dtype=np.uint8)
        signs.append(np.unpackbits(packed).reshape(cuts, 4, 8).astype(np.float32) * 2 - 1)
    return torch.as_tensor(np.stack(signs), device=panel.device, dtype=panel.dtype)


@torch.no_grad()
def support_cues(history, rows, helper):
    errors, powers, agreements, substitutes = [], [], [], []
    for cut in CUTS:
        forecast = torch.cat([helper.forecasts(x[:, :, :cut].contiguous())[0] for x in history.split(8)])
        errors.append((history[:, :, cut:cut+4] - forecast) / SCALE)
    for e in errors:
        power = space(e.square()).mean(dim=2)
        powers.append(power.sqrt().asinh())
    signs = metadata_sign(rows, len(CUTS), history)
    for i in range(1, len(errors)):
        a, b = errors[i-1], errors[i]
        denominator = (space(a.square() + 1e-10).mean(dim=(1, 2)) * space(b.square() + 1e-10).mean(dim=(1, 2))).sqrt()
        overlap = lambda left, right: (space(left * right).mean(dim=(1, 2)) / denominator).clamp(-1, 1)
        aligned = overlap(a, b)
        flipped = aligned * signs[:, i-1] * signs[:, i]
        shifted = overlap(a, b.roll(2, dims=2))
        amplitude = denominator.sqrt().asinh()
        agreements.extend((aligned, aligned * amplitude))
        substitutes.append(((flipped, flipped * amplitude), (shifted, shifted * amplitude)))
    return dict(
        power=torch.cat(powers, dim=1),
        aligned=torch.stack(agreements, dim=1),
        flipped=torch.stack([x for q, _ in substitutes for x in q], dim=1),
        shifted=torch.stack([x for _, q in substitutes for x in q], dim=1),
    )


def features(p, anchor, cue, arm):
    c = p["c"]
    d = anchor - c
    x = p["x"]
    h = p["h"]
    b = p["b"]
    rate = torch.as_tensor(p["rows"].rate.to_numpy(), device=d.device)
    cadence = (rate.to(d) - 1.5).view(-1, 1, 1, 1, 1).expand_as(tiled(d[:, :1]))
    one = torch.ones_like(cadence)
    if arm == "clock":
        return torch.cat((one, cadence), dim=1)
    lead = (torch.arange(5, device=d.device, dtype=d.dtype) / 4 - 0.5).view(1, 1, 5, 1, 1).expand_as(one)
    recent = x[:, :, -1:]
    observed_speed = rms(x).mean(dim=2, keepdim=True).expand_as(one.repeat_interleave(4, dim=2).repeat_interleave(8, dim=3).repeat_interleave(8, dim=4))
    observed_change = x.diff(dim=2).square().mean(dim=(1, 2), keepdim=True).sqrt().expand_as(observed_speed)
    reference = c - recent
    d_power = moments(d, d)
    d_amp = d_power.sqrt()
    ref_amp = moments(reference, reference).sqrt()
    native_gap = moments(b-c, b-c).sqrt()
    history_gap = moments(h-c, h-c).sqrt()
    signed = moments(reference, d) / (ref_amp * d_amp).clamp_min(1e-9)
    mean_change = (x[:, :, -1:] - x[:, :, -5:-4]).expand_as(d)
    support_flow = moments(mean_change, d) / (moments(mean_change, mean_change).sqrt() * d_amp).clamp_min(1e-9)
    fixed = torch.cat((one, cadence, lead, lead*cadence, (d_amp/SCALE).asinh(), (ref_amp/SCALE).asinh(),
                       (native_gap/SCALE).asinh(), (history_gap/SCALE).asinh(),
                       (tiled(observed_speed)/SCALE).asinh(), (tiled(observed_change)/SCALE).asinh(),
                       signed.clamp(-1, 1), support_flow.clamp(-1, 1)), dim=1)
    if arm == "query":
        return fixed
    support = [cue["power"]]
    if arm != "power":
        support.append(cue[arm])
    return torch.cat((fixed, *(z.unsqueeze(2).expand(-1, -1, fixed.shape[2], -1, -1) for z in support)), dim=1)


def vector(d):
    return d.movedim(1,-1).reshape(-1,d.shape[1]).double()


def fit(q, power, cross, penalty):
    """The physical least-squares problem using block dot products as sufficient statistics."""
    x = vector(q)
    w = power.reshape(-1).double()
    z = cross.reshape(-1).double()
    mean = (w[:, None] * x).sum(0) / w.sum()
    std = ((w[:, None] * (x - mean).square()).sum(0) / w.sum()).sqrt().clamp_min(.12)
    std[0], mean[0] = 1., 0.
    x = (x-mean) / std
    total = w.sum()
    system = (x.T * w) @ x / total
    offset = x.T @ z / total
    regularization = torch.eye(x.shape[1], device=x.device, dtype=x.dtype)*penalty
    regularization[:2,:2] = 0.
    coef = torch.linalg.solve(system + regularization, offset)
    return mean, std, coef


def inferred(q, weights):
    mean, std, coef = weights
    z = ((vector(q)-mean)/std @ coef).reshape(q.shape[0],1,*q.shape[2:])
    return z.to(q).clamp(-1, 1)


def select(p, j, tab=None):
    return dict(**{k:p[k][j] for k in ("x","y","c","h","b")},
                rows=p["rows"].iloc[j] if tab is None else tab)


def physical(rows, label, p, idx, prediction, fold, step=0):
    rows.extend(readouts(inputs(p, idx), prediction, label, step, SEED, "numerical", fold))


def diagnose(p, d, gain, scope, fold, arm):
    strength = moments(d,d)
    actual = moments(p["y"]-p["c"],d)
    optimal = (actual / strength.clamp_min(1e-12)).clamp(-1,1)
    net = 2*gain*actual - gain.square()*strength
    fields = [gain, strength, actual, optimal, net]
    labels = ["gain", "direction_energy", "direction_alignment", "oracle_gain", "net_utility"]
    coord = np.indices(strength.shape[2:]).reshape(3,-1).T
    values = torch.cat(fields,dim=1).movedim(1,-1).reshape(-1,len(fields)).cpu().numpy()
    table = pd.DataFrame(values, columns=labels)
    info = p["rows"][["file","group","rate","boundary"]].reset_index(drop=True)
    table = pd.concat((info.loc[info.index.repeat(len(coord))].reset_index(drop=True), table), axis=1)
    table[["block","tile_y","tile_x"]] = np.tile(coord,(len(info),1))
    return table.assign(scope=scope, fold=fold, arm=arm)


def main():
    panels, encoded, identity = load_panels()
    _, narrow, broad, _ = panels
    source = extended(narrow, broad, LOAD_FIELDS, ("basis","extras"))
    raw = extended(encoded[1], encoded[2], ("c","y"), ("features",))
    fit_dir, state_dir = COVERAGE / str(SEED), STATE / str(SEED)
    weights = read_json(fit_dir / "receipt.json")
    helper = Support()
    OUT.mkdir(parents=True,exist_ok=True)
    stamp = dict(
        code=sha_file(__file__), protocol=sha_file(ROOT/"PROTOCOL.md"), data=identity, seed=SEED,
        released_fit=sha_file(fit_dir/"receipt.json"), crossfit=sha_file(state_dir/"receipt.json"),
        folds=[list(g) for g in FOLDS], arms=list(ARMS), ridge=RIDGE, cuts=list(CUTS),
        no_confirmation_contact=True,
    )
    lock = OUT / "definition.json"
    if lock.is_file():
        assert read_json(lock) == stamp
    else:
        write(lock, stamp)
    model, records, terms, roster = {}, [], [], []
    for fold, held in enumerate(FOLDS):
        slots = partition(catalog(), held)
        ii, table = indices(source["rows"], slots, 1)
        train = select(source, ii, table)
        roster.append(table[["actual_file","group","rate","boundary"]].assign(fold=fold))
        anchor, reader = anchors(pick(raw,ii,table,("c","y"),("features",)), fold, fit_dir, state_dir, weights)
        direction = anchor - train["c"]
        cross = moments(train["y"]-train["c"],direction)
        power = moments(direction,direction)
        tcue = support_cues(train["x"],train["rows"],helper)
        fit = {arm:fit_model(train, anchor, tcue, arm, power, cross) for arm in ARMS}
        for arm, values in fit.items():
            model[f"{fold}/{arm}"] = [z.cpu().tolist() for z in values]
        for scope, p, e in zip(PANEL_NAMES,panels,encoded):
            _, j = fold_arrays(p["rows"].to_dict("records"),held)
            q = select(p,j)
            assert not set(table.actual_file)&set(q["rows"].file) and not set(table.group)&set(q["rows"].group)
            current = predict(reader,e,j,"solve_blank").cuda()
            d = current - q["c"]
            vc = support_cues(q["x"],q["rows"],helper)
            files = []
            for name, output in p["refs"].items():
                physical(files,name,p,j,output[j],fold)
            physical(files,"frozen_broad_field",p,j,current,fold)
            for arm, learned in fit.items():
                gain = inferred(features(q,current,vc,arm),learned)
                result = q["c"] + spread(gain)*d
                physical(files,arm,p,j,result,fold,480)
                terms.append(diagnose(q,d,gain,scope,fold,arm))
            records.extend(dict(row,scope=scope) for row in files)
        print(f"fold {fold} complete with {len(table)} training windows and held groups {held}",flush=True)
    details = pd.DataFrame(records)
    registry = ["scope","file","boundary","rate","arm","checkpoint"]
    assert not details.duplicated(registry+["lead"]).any() and details.groupby(registry).lead.nunique().eq(20).all()
    details = details.assign(first=details.mse.where(details.lead.eq(1)), early5=details.mse.where(details.lead.le(5)),
                             late5=details.mse.where(details.lead.ge(16)))
    details.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(terms,ignore_index=True).to_csv(OUT/"directional_blocks.csv.gz",index=False,compression=GZIP)
    pd.concat(roster,ignore_index=True).to_csv(OUT/"roster.csv",index=False)
    write(OUT/"parameters.json", model)
    write(OUT/"receipt.json", dict(definition=sha_file(lock), updates=0, fitted=len(model), new_native_denoises=0,
                                  new_confirmation_opened=0,
                                  products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


def fit_model(train, anchor, cues, arm, power, cross):
    design = features(train,anchor,cues,arm)
    assert design.isfinite().all()
    return fit(design,power,cross,0. if arm=="clock" else RIDGE)


if __name__ == "__main__":
    main()
