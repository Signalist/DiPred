"""Retrain the old parameter-matched state family on the registered numerical folds."""
import argparse
import inspect
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from calibrate import coefficients, sufficient
from cylinder_data import BASE
from episode_data import Support
from fit_cylinder_state import SNAPSHOTS, features, predict, restore, train_model, verify_clock
from fit_density import matched_draws
from fit_signed_state import inputs as scoring_meta, readouts
from freeze_states import RECEIPT as LEGACY_ISSUE, read as legacy
from issue_training_windows import DEFINITION, ISSUED, ROOT, TARGET, checked_receipt, previous
from motion_controls import transformed
from projected_phase import short_issues
from ridge_data import FOLDS, fold_arrays
from run_innovations import read_json
from run_window_factor import boundary_plan, orders
from score_external import GZIP
from sequence_model import UNIT, ResidualState
from train_prefix import configure


OUT = ROOT/"fit"
INITIAL_TRAINER = "ac72a495214e82b78d6fe90db51c60889b05d03a49d7007543caf84dd922388d"
ARMS = {
    "two_parallel": ("parallel","full","native","motion",False),
    "six_parallel": ("parallel","full","native","motion",True),
    "six_recurrent": ("motion_support","full","native","motion",True),
    "six_signed": ("native_k4","full","native","signed",True),
    "six_history_query": ("motion_support","full","strict_full","motion",True),
    "six_pure_parallel": ("parallel","strict_full","strict_full","motion",True),
    "six_pure_recurrent": ("motion_support","strict_full","strict_full","motion",True),
}
CALIBRATED = ("global_scale","clock_scale","mean_motion_scale")
FIELDS = ("dot","energy","window_mean_dot","window_mean_energy","dynamic_dot","dynamic_energy")
SHARED = ("native","simple_refit","strong_direct","linear","strong_state_history",
          "ordinary_ridge","ordinary_logit","empirical","fforma6","persistence","past_mean","prior_final")
FROZEN = ("full","strict_full","fit_blend")


def train_windows():
    xfile, xr = checked_receipt(ISSUED,"issued")
    yfile, yr = checked_receipt(TARGET,"target")
    assert yr["issue"]==sha_file(ISSUED) and xr["target_values_read"]==0
    x,y = (torch.load(p,map_location="cpu",weights_only=False) for p in (xfile,yfile))
    assert all(a=={k:b[k] for k in a} for a,b in zip(y["rows"],x["rows"]))
    return dict(x=x["x"],y=y["y"],rows=y["rows"],refs=x["refs"])


def panel(archive, helper):
    fields = {k:v.cuda() for k,v in archive["refs"].items()}
    x = archive["x"].cuda().contiguous()
    h = torch.cat([short_issues(x[j:j+8],helper) for j in range(0,len(x),8)])
    rows = pd.DataFrame(archive["rows"]).reset_index(drop=True)
    y = archive["y"].cuda()
    verify_clock(rows,dict(x=x,y=y))
    assert x.shape==y.shape and h.shape==(len(x),2,12,32,64)
    return dict(x=x,y=y,refs=fields,rows=rows,hindcast=h)


def sources(seed):
    registered,provenance = previous(include_targets=True)
    old = dict(x=registered["x"],y=registered["y"],rows=registered["rows"])
    common = {k:registered["shared"][k] for k in SHARED}
    old["refs"] = {**common,**{k:registered["predictions"]["42"][k] for k in FROZEN}}
    for k in ("full","strict_full"):
        old["refs"][k+"_ensemble"] = torch.stack([r[k] for r in registered["predictions"].values()]).mean(0)
    prior = legacy("numerical")
    key = ("file","rate","boundary","origin")
    assert all(tuple(a[k] for k in key)==tuple(b[k] for k in key) for a,b in zip(old["rows"],prior["rows"]))
    assert torch.equal(prior["bank"]["x"],old["x"])
    assert torch.equal(prior["bank"]["native"],registered["shared"]["native"])
    assert len(prior["rows"])==len(old["rows"])==64
    old["refs"].update({k:prior["forecasts"][str(seed)][k] for k in
                        ("motion_fit_clock","motion_parallel","motion_history_query","motion_zero_native")})
    old["refs"]["spatial_midpoint"] = prior["bank"][BASE]
    helper = Support()
    return panel(old,helper),panel(train_windows(),helper),provenance


def combined(old, new, ids, more):
    return dict(x=torch.cat((old["x"][ids],new["x"][more])),y=torch.cat((old["y"][ids],new["y"][more])),
                hindcast=torch.cat((old["hindcast"][ids],new["hindcast"][more])),
                refs={k:torch.cat((old["refs"][k][ids],new["refs"][k][more])) for k in ("native","full","strict_full")},
                rows=pd.concat((old["rows"].iloc[ids],new["rows"].iloc[more]),ignore_index=True))


def bank_for(p, arm, ids=None, targets=True):
    mode,base,query,support,_ = ARMS[arm]
    if ids is None:
        ids = slice(None)
        meta = p["rows"]
    else:
        meta = p["rows"].iloc[ids].reset_index(drop=True)
    bank = {"x":p["x"][ids], BASE:p["refs"][base][ids], "native":p["refs"][query][ids], "hindcast":p["hindcast"][ids]}
    if targets:
        bank["y"] = p["y"][ids]
    if mode=="parallel" and support=="motion":
        bank = transformed(bank,meta,"motion_parallel",{})
    return bank,meta


def fit_arm(bank, meta, arm, order, path, seed, definition):
    mode = ARMS[arm][0]
    path.mkdir(exist_ok=True,parents=True)
    receipt = path/"receipt.json"
    if receipt.is_file():
        r = read_json(receipt)
        assert r["definition"]==definition and read_json(path/"order.json")==order
        assert all(sha_file(path/k)==v for k,v in r["products"].items())
        return r["model"]
    scales = bank[BASE].new_full((len(meta),),UNIT**2)
    details = train_model(bank,meta,mode,[torch.as_tensor(j,device="cuda") for j in order],seed,scales,path)
    model = dict(heads={mode:details})
    write(path/"order.json",order)
    write(receipt,dict(definition=definition,model=model,updates=len(order),
                       products={f.name:sha_file(f) for f in path.iterdir() if f!=receipt}))
    return model


def calibrate(net, assembled, active, fold):
    unseen = [i for i in range(len(assembled["rows"])) if i not in active]
    bank,meta = bank_for(assembled,"two_parallel",unseen,targets=False)
    owner = assembled["rows"].loc[unseen,["file","rate","boundary","panel"]].reset_index(drop=True)
    owner["source"] = owner.panel.eq("interior_training").map({True:"interior",False:"edge"})
    counts = owner.groupby(["file","source","rate"]).size().unstack("source")
    assert counts.edge.eq(1).all() and counts.interior.eq(3).all()
    delta = predict(net,bank,meta,"parallel")-bank[BASE]
    error = assembled["y"][unseen]-bank[BASE]
    values = sufficient(error,delta).cpu().numpy()
    rows = pd.concat((owner[["file","rate","boundary","source"]],pd.DataFrame(values,columns=FIELDS)),axis=1).assign(fold=fold)
    fit = coefficients(rows.groupby(["fold","file","rate","source"],as_index=False)[list(FIELDS)].mean())
    return rows,fit


def calibrated(delta, labels, fit):
    marked = fit.set_index("rate").loc[[r["rate"] for r in labels.rows]]
    scales = {k:delta.new_tensor(marked[k].to_numpy()).view(-1,1,1,1,1) for k in marked}
    mid = delta.mean(2,keepdim=True)
    return (delta*scales["global_scale"],delta*scales["clock_scale"],mid*scales["mean_scale"]+(delta-mid)*scales["motion_scale"])


def terms(meta, center, pred, arm, step, seed, fold):
    e = meta.target-center
    d = pred-center
    views = torch.stack(tuple(v.mean((1,3,4)) for v in (e.square(),2*e*d,d.square())),dim=2)
    return [dict(panel="numerical",fold=fold,file=r["file"],group=r["group"],boundary=r["boundary"],rate=r["rate"],
                 arm=arm,checkpoint=step,seed=seed,lead=t,anchor_mse=q[0],twice_dot=q[1],energy=q[2])
            for r,row in zip(meta.rows,views.tolist()) for t,q in enumerate(row,1)]


def run(seed, parallel_only=False):
    configure()
    torch.set_num_threads(4)
    old,new,past = sources(seed)
    out = OUT/str(seed)
    out.mkdir(exist_ok=True,parents=True)
    definition = out/"definition.json"
    requested = ("two_parallel","six_parallel") if parallel_only else tuple(ARMS)
    config = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"FIT_PROTOCOL.md"),
                  issue=sha_file(ISSUED),target=sha_file(TARGET),registration=sha_file(DEFINITION),previous=past,
                  legacy_issue=sha_file(LEGACY_ISSUE),network=sha_file(inspect.getfile(ResidualState)),
                  optimizer=sha_file(inspect.getfile(train_model)),steps=list(SNAPSHOTS),seed=seed,
                  arms={k:list(ARMS[k]) for k in requested})
    if parallel_only:
        config["replication_protocol"] = sha_file(ROOT/"AMPLITUDE_REPLICATION.md")
    if definition.exists():
        registered = read_json(definition)
        if registered["code"]==INITIAL_TRAINER:
            config["code"] = INITIAL_TRAINER
        assert registered==config
    else:
        write(definition,config)
    stamp = sha_file(definition)
    structure = boundary_plan(old["rows"])
    scores, energy, exposures, fit_coefficients, fitted = [],[],[],[],{}
    for fold, groups in enumerate(FOLDS):
        a,held = fold_arrays(old["rows"].to_dict("records"),groups)
        b,_ = fold_arrays(new["rows"].to_dict("records"),groups)
        draws = matched_draws(old["rows"],new["rows"],a,b,seed+fold)
        choices = matching_schedules(old,new,a,b,seed+fold,structure,draws)
        batch = combined(old,new,a,b)
        meta = scoring_meta(old,held)
        before = bank_for(batch,"six_parallel")
        after = bank_for(batch,"six_recurrent")
        for x,y in zip(features(*before,"parallel"),features(*after,"motion_support")):
            torch.testing.assert_close(x,y,rtol=2e-6,atol=1e-7)
        for label, pred in old["refs"].items():
            scores.extend(readouts(meta,pred[held],label,0,seed,"numerical",fold))
        for arm in requested:
            mode,base,_,_,wide = ARMS[arm]
            order = choices["six"] if wide else choices["two"]
            path = out/str(fold)/arm
            fit_bank,index = bank_for(batch,arm)
            saved = fit_arm(fit_bank,index,arm,order,path,seed,stamp)
            fitted[f"{fold}/{arm}"] = sha_file(path/"receipt.json")
            field,ix = bank_for(old,arm,held,targets=False)
            center = old["refs"][base][held].cpu()
            for step in SNAPSHOTS:
                model = restore(mode,step,path,saved).eval()
                output = predict(model,field,ix,mode).cpu()
                scores.extend(readouts(meta,output,arm,step,seed,"numerical",fold))
                energy.extend(terms(meta,center,output,arm,step,seed,fold))
                if arm=="two_parallel" and step==SNAPSHOTS[-1]:
                    views,coefs = calibrate(model,batch,{i for step_ids in order for i in step_ids},fold)
                    exposures.append(views)
                    fit_coefficients.append(coefs)
                    for label,d in zip(CALIBRATED,calibrated(output-center,meta,coefs)):
                        scores.extend(readouts(meta,center+d,label,step,seed,"numerical",fold))
                        energy.extend(terms(meta,center,center+d,label,step,seed,fold))
            print(seed,fold,arm,"trained and scored",flush=True)
    physical = pd.DataFrame(scores)
    k = ["panel","file","boundary","rate","seed","arm","checkpoint"]
    assert not physical.duplicated(k+["lead"]).any() and physical.groupby(k).lead.nunique().eq(20).all()
    physical.assign(first=physical.mse.where(physical.lead.eq(1)),early5=physical.mse.where(physical.lead.le(5)),
                    late5=physical.mse.where(physical.lead.ge(16))).to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(energy).to_csv(out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(exposures,ignore_index=True).to_csv(out/"unused_time_windows.csv",index=False)
    pd.concat(fit_coefficients,ignore_index=True).to_csv(out/"training_only_coefficients.csv",index=False)
    write(out/"receipt.json",dict(definition=stamp,fits=fitted,updates=len(fitted)*SNAPSHOTS[-1],
        new_native_denoises=0,new_confirmation_opened=0,products={n:sha_file(out/n) for n in
        ("physical_leads.csv.gz","signed_leads.csv.gz","unused_time_windows.csv","training_only_coefficients.csv")}))


def matching_schedules(old,new,a,b,seed,plan,initial):
    x = old["rows"].iloc[a].reset_index(drop=True)
    y = new["rows"].iloc[b].reset_index(drop=True)
    first,_ = orders(x,y,initial["original"],initial["added"],plan)
    tail = matched_draws(old["rows"],new["rows"],a,b,seed+13219)
    last,_ = orders(x,y,tail["original"],tail["added"],plan)
    count = SNAPSHOTS[-1]-len(initial["original"])
    assert 0<=count<=len(tail["original"])
    return {"two":first["mixed"]+last["mixed"][:count],"six":first["added_no_support"]+last["added_no_support"][:count]}


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--parallel-only",action="store_true")
    options = parser.parse_args()
    run(options.seed,options.parallel_only)
