"""Fit the same signed-context residual head on a two-by-two forecast component design."""
import argparse
import inspect

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from episode_data import Support
from fit_coordinate import STEPS, fit, restore
from fit_numerical import SHARED, panel, terms, train_windows
from fit_signed_state import inputs, readouts, schedule
from native_components_history import RECEIPT as HISTORY_ISSUE, ROOT, SEEDS, load
from issue_training_windows import TARGET, previous
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from score_external import GZIP
from signed_state_model import SignedState, prepare
from train_prefix import configure

ANCHOR = "strict_full_ensemble"
HISTORY = "strict_full"
NATIVE = "native"
ARMS = {
    "history_query": (False, False),
    "native_mean": (True, False),
    "native_dynamic": (False, True),
    "native_full": (True, True),
}
OUT = ROOT/"fit"


def fields(old, new, ids, extra):
    return dict(x=torch.cat((old["x"][ids],new["x"][extra])),
                hindcast=torch.cat((old["hindcast"][ids],new["hindcast"][extra])),
                y=torch.cat((old["y"][ids],new["y"][extra])),
                refs={k:torch.cat((old["refs"][k][ids],new["refs"][k][extra])) for k in (ANCHOR,HISTORY,NATIVE)},
                rows=pd.concat((old["rows"].iloc[ids],new["rows"].iloc[extra]),ignore_index=True))


def datasets():
    history, proof = load()
    registered, prior = previous(include_targets=True)
    old = dict(x=registered["x"],y=registered["y"],rows=registered["rows"])
    old["refs"] = {k:registered["shared"][k] for k in SHARED}
    for k in ("full","fit_blend",HISTORY):
        old["refs"][k] = registered["predictions"]["42"][k]
    for k in ("full",HISTORY):
        old["refs"][k+"_ensemble"] = torch.stack([registered["predictions"][str(s)][k] for s in SEEDS]).mean(0)
    new = train_windows()
    assert all(all(r[k]==h[k] for k in ("file","boundary","rate")) for r,h in zip(new["rows"],history["rows"]))
    new["refs"] = {NATIVE:new["refs"][NATIVE],HISTORY:history["history_query"],ANCHOR:history["history_ensemble"]}
    helper = Support()
    return panel(old,helper), panel(new,helper),dict(previous=prior, history=sha_file(HISTORY_ISSUE), target=sha_file(TARGET))


def query(native, history, arm):
    use_mean,use_dynamic = ARMS[arm]
    if use_mean == use_dynamic:
        return native if use_mean else history
    if use_mean:
        return native.mean(dim=2,keepdim=True) + (history-history.mean(dim=2,keepdim=True))
    return history.mean(dim=2,keepdim=True) + (native-native.mean(dim=2,keepdim=True))


def check_components(refs):
    b,h = refs[NATIVE],refs[HISTORY]
    mean, motion = query(b,h,"native_mean"),query(b,h,"native_dynamic")
    mb,mh = b.mean(dim=2,keepdim=True),h.mean(dim=2,keepdim=True)
    for got,want in ((mean.mean(dim=2,keepdim=True),mb),
                     (motion.mean(dim=2,keepdim=True),mh),
                     (mean-mb, h-mh), (motion-mh,b-mb),
                     (mean+motion,b+h)):
        torch.testing.assert_close(got,want,atol=2e-7,rtol=3e-6)


def features(panel, arm, ids=slice(None)):
    x = panel["x"][ids]
    center = panel["refs"][ANCHOR][ids]
    h = panel["refs"][HISTORY][ids]
    b = h if arm=="history_query" else panel["refs"][NATIVE][ids]
    rates = torch.as_tensor(panel["rows"].iloc[ids].rate.to_numpy(),device=x.device)
    encoded = prepare(x,center,query(b,h,arm),h,panel["hindcast"][ids],rates,"parallel")
    return center,encoded


def prediction(net, center, data):
    vectors = [p.split(8) for p in data]
    with torch.inference_mode():
        delta = torch.cat([net(*chunk,"parallel")[0] for chunk in zip(*vectors)])
    return (center+delta).cpu()


def mean_risk_diagnostics(meta, center, pred, arm, step, seed, fold):
    result = terms(meta,center,pred,arm,step,seed,fold)
    e, d = meta.target-center, pred-center
    em, dm = e.mean(2), d.mean(2)
    means = [a.mean((1,2,3)).tolist() for a in (em.square(),2*em*dm,dm.square())]
    for i,r in enumerate(result):
        for key, values in zip(("mean_anchor","mean_twice_dot","mean_energy"),means):
            r[key] = values[i//20]
    return result


def train(seed, audit=False):
    configure()
    torch.set_num_threads(4)
    old,new,proof = datasets()
    for p in (old,new):
        check_components(p["refs"])
    dest = OUT/str(seed)
    dest.mkdir(exist_ok=True,parents=True)
    definition = dest/"definition.json"
    spec = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),
                fitter=sha_file(inspect.getfile(fit)),model=sha_file(inspect.getfile(SignedState)),
                sources=proof,seed=seed,arms={k:list(v) for k,v in ARMS.items()},steps=list(STEPS),folds=[list(g) for g in FOLDS])
    if definition.is_file():
        assert read_json(definition) == spec
    else:
        write(definition,spec)
    stamp = sha_file(definition)
    scores,energy,exposure,models = [],[],[],{}
    for fold,groups in enumerate(FOLDS):
        ids, held = fold_arrays(old["rows"].to_dict("records"),groups)
        extra,_ = fold_arrays(new["rows"].to_dict("records"),groups)
        train_data = fields(old,new,ids,extra)
        assert set(train_data["rows"].file).isdisjoint(old["rows"].iloc[held].file)
        counts = train_data["rows"].groupby(["file","rate"]).boundary.nunique()
        assert counts.eq(6).all()
        order = schedule(train_data,list(range(len(train_data["x"]))),seed+fold)
        held_meta = inputs(old,held)
        exposure.append(dict(fold=fold,training_originals=int(counts.size//2),training_windows=len(train_data["x"]),
                             held_originals=old["rows"].iloc[held].file.nunique(),held_windows=len(held)))
        for k,v in old["refs"].items():
            scores.extend(readouts(held_meta,v[held],k,0,seed,"numerical",fold))
        for arm in ARMS:
            center,cues = features(train_data,arm)
            if audit:
                torch.manual_seed(seed)
                net = SignedState().cuda()
                delta,state = net(*(p[:2] for p in cues),"parallel")
                assert torch.equal(center[:2]+delta,center[:2]) and torch.isfinite(state).all()
                (delta+center[:2]-train_data["y"][:2]).square().mean().backward()
                assert net.output.weight.grad.norm().item() > 0
                print(fold,arm,"zero increment and backprop verified",flush=True)
                continue
            folder = dest/str(fold)/arm
            fit((center,cues,train_data["y"]),order,"fixed",folder,stamp,seed)
            models[str(folder.relative_to(dest))] = sha_file(folder/"receipt.json")
            center_held,query_held = features(old,arm,held)
            for step in STEPS:
                net = restore(folder,step)
                pred = prediction(net,center_held,query_held)
                scores.extend(readouts(held_meta,pred,arm,step,seed,"numerical",fold))
                energy.extend(mean_risk_diagnostics(held_meta,center_held.cpu(),pred,arm,step,seed,fold))
            print(seed,fold,arm,"fit and evaluated",flush=True)
    if audit:
        return
    physical = pd.DataFrame(scores)
    indices = ["panel","file","boundary","rate","arm","checkpoint","seed"]
    assert not physical.duplicated(indices+["lead"]).any() and physical.groupby(indices).lead.nunique().eq(20).all()
    physical = physical.assign(first=physical.mse.where(physical.lead.eq(1)),
                               early5=physical.mse.where(physical.lead.le(5)),
                               late5=physical.mse.where(physical.lead.ge(16)))
    physical.to_csv(dest/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(energy).to_csv(dest/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(exposure).to_csv(dest/"coverage.csv",index=False)
    write(dest/"receipt.json",dict(definition=stamp,fits=models,updates=len(models)*STEPS[-1],new_native_denoises=0,
        new_confirmation_opened=0,products={p.name:sha_file(p) for p in dest.iterdir() if p.is_file() and p.name!="receipt.json"}))


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--audit",action="store_true")
    args = parser.parse_args()
    train(args.seed,args.audit)
