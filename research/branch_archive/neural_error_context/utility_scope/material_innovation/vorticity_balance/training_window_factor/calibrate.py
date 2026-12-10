"""Test whether sample-independent rescaling explains the two-to-six-window gain."""
import argparse

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from canonical_fields import source
from fit_coordinate import STEPS, fit, issue, restore
from fit_density import OUT as DENSITY, matched_draws, prepared, training_source
from fit_signed_state import BASE, inputs, readouts
from run_innovations import read_json
from run_window_factor import FIT, HEAD, ROOT, WIDE, boundary_plan, load_scoring, orders
from score_coverage import compare
from score_external import GZIP, METRICS
from score_grouped import grouped_bounds
from train_prefix import configure


OUT = ROOT/"calibration"
METHODS = ("global_scale","clock_scale","mean_motion_scale")
ORIGINAL_TRAINER = "52534ef5dcd07f7f48fcd87420424c88218ff5cd9f4ec298f5bb8763b099ef51"


@torch.no_grad()
def estimate_terms(net, c, features, y, picks):
    result = []
    for i in range(0,len(picks),8):
        ids = picks[i:i+8]
        d,_ = net(*(q[ids] for q in features),"parallel")
        e = y[ids]-c[ids]
        result.append(sufficient(e,d).cpu())
    return torch.cat(result).numpy()


def sufficient(e,d):
    em,dm = e.mean(2,keepdim=True),d.mean(2,keepdim=True)
    v,w = e-em,d-dm
    shape = (1,2,3,4)
    return torch.stack(((e*d).mean(shape),d.square().mean(shape),(em*dm).mean(shape),dm.square().mean(shape),
                        (v*w).mean(shape),w.square().mean(shape)),dim=1)


def coefficient(frame, num, den):
    cols = [num,den]
    balanced = frame.groupby(["file","rate"])[cols].mean().mean()
    assert balanced[den]>0
    return float((balanced[num]/balanced[den]).clip(0,2))


def coefficients(raw):
    fits = []
    for fold,g in raw.groupby("fold"):
        s = coefficient(g,"dot","energy")
        for rate,p in g.groupby("rate"):
            a = coefficient(p,"dot","energy")
            c = coefficient(p,"window_mean_dot","window_mean_energy")
            d = coefficient(p,"dynamic_dot","dynamic_energy")
            fits.append(dict(fold=fold,rate=rate,global_scale=s,clock_scale=a,mean_scale=c,motion_scale=d))
    return pd.DataFrame(fits)


def training_profile(seed, before, after, folds, issued, plan, folder, binding):
    profile, model_hashes = [],{}
    names = ["dot","energy","window_mean_dot","window_mean_energy","dynamic_dot","dynamic_energy"]
    for fold,(old_ids,held,center,_) in folds.items():
        v = issued[str(fold)]
        new_ids = v["indices"]
        originals = before["rows"].iloc[old_ids].reset_index(drop=True)
        additional = after["rows"].iloc[new_ids].reset_index(drop=True)
        c,features,y = prepared(before,after,old_ids,new_ids,center,v["fields"].cuda(),HEAD)
        pairs, descriptors = orders(originals,additional,*[
            read_json(DENSITY/str(seed)/str(fold)/scope/HEAD/"order.json") for scope in ("original","added")],plan)
        allowed_mixed = sorted({i for step in pairs["mixed"] for i in step})
        files = sorted(set(originals.file))
        assert set(files).isdisjoint(before["rows"].iloc[held].file)
        for k in range(3):
            hold = set(files[k::3])
            a = [i for i in old_ids if before["rows"].loc[i,"file"] not in hold]
            b = [i for i in new_ids if after["rows"].loc[i,"file"] not in hold]
            inner = matched_draws(before["rows"],after["rows"],a,b,seed+fold*11+k)
            draws, _ = orders(before["rows"].iloc[a].reset_index(drop=True),after["rows"].iloc[b].reset_index(drop=True),
                              inner["original"],inner["added"],plan)
            outer_indices = descriptors.index[~descriptors.file.isin(hold)].tolist()
            assert len(outer_indices)==len(a)+len(b)
            batches = [[outer_indices[i] for i in batch] for batch in draws["mixed"]]
            model = folder/str(fold)/str(k)
            fit((c,features,y),batches,HEAD,model,binding,seed)
            model_hashes[f"{fold}/{k}"] = sha_file(model/"receipt.json")
            test = [i for i in allowed_mixed if descriptors.loc[i,"file"] in hold]
            assert set(test).isdisjoint(i for batch in batches for i in batch)
            rows = descriptors.loc[test,["file","group","boundary","rate"]].reset_index(drop=True)
            values = estimate_terms(restore(model,STEPS[-1]),c,features,y,test)
            profile.append(pd.concat((rows,pd.DataFrame(values,columns=names)),axis=1).assign(fold=fold))
            print(seed,fold,k,"mixed-head calibration held",len(hold),"original files",flush=True)
    return pd.concat(profile,ignore_index=True),model_hashes


def score(raw, seed):
    out = []
    pairs = [(method,r) for method in METHODS for r in ("mixed",WIDE,BASE)]
    for panel,p in raw.groupby("panel"):
        f = p.assign(clock=p.rate,label=p.arm).groupby(["domain","group","file","clock","label"],as_index=False)[list(METRICS)].mean()
        for a,b in pairs:
            for m in METRICS:
                interval,n = grouped_bounds(f,m,a,b)
                for k in compare(f,m,a,b):
                    if k["domain"]!="macro":
                        j = k["rate"]
                        out.append(dict(seed_set=seed,panel=panel,arm=a,reference=b,metric=m,groups=n,
                                        group_lo=interval[0,j],group_hi=interval[1,j],**k))
    return out


def evaluate(data, folds, seed, coef):
    source = FIT/str(seed)
    stamp = read_json(source/"receipt.json")
    actual, _ = load_scoring(source/"receipt.json")
    wide, _ = load_scoring(DENSITY/str(seed)/"receipt.json")
    known = wide[(wide.arm.eq(WIDE)&wide.checkpoint.eq(STEPS[-1])) | (wide.arm.eq(BASE)&wide.checkpoint.eq(0))]
    result = []
    ref, oracle = [], []
    for fold,(_,held,_,_) in folds.items():
        parts = [("old",data["old"],held)]
        if fold==0:
            expanded = data["expanded"]
            parts.append(("expanded",expanded,list(range(len(expanded["x"])))))
        holder = source/str(fold)/"mixed"
        assert sha_file(holder/"receipt.json")==stamp["fits"][f"{fold}/mixed"]
        net = restore(holder,STEPS[-1])
        scales = coef[coef.fold.eq(fold)].set_index("rate")
        for panel,p,ids in parts:
            c = p["refs"][BASE][ids].cpu()
            meta = inputs(p,ids)
            f,_ = issue(p,ids,net,HEAD)
            ref.extend(readouts(meta,f,"mixed",480,seed,panel,fold))
            d = f-c
            dm = d.mean(2,keepdim=True)
            residual = meta.target-c
            value = sufficient(residual,d).numpy()
            for j,r in enumerate(meta.rows):
                oracle.append(dict(panel=panel,file=r["file"],rate=r["rate"],seed=seed,
                    mse=residual[j].square().mean().item(),dot=value[j,0],energy=value[j,1],
                    window_mean_dot=value[j,2],window_mean_energy=value[j,3],
                    dynamic_dot=value[j,4],dynamic_energy=value[j,5]))
            s = scales.loc[[r["rate"] for r in meta.rows]]
            w = {k:torch.tensor(s[k].to_numpy(),dtype=d.dtype).view(-1,1,1,1,1) for k in s.columns}
            estimates = (d*w["global_scale"],d*w["clock_scale"],dm*w["mean_scale"]+(d-dm)*w["motion_scale"])
            for name,inc in zip(METHODS,estimates):
                result.extend(readouts(meta,c+inc,name,480,seed,panel,fold))
    key = ["panel","file","boundary","rate","lead"]
    p = actual[actual.arm.eq("mixed")&actual.checkpoint.eq(480)]
    parity = p.merge(pd.DataFrame(ref),on=key,validate="one_to_one")
    assert len(parity)==len(p) and (parity.mse_x-parity.mse_y).abs().max()<1e-8
    physical = pd.DataFrame(result)
    physical = physical.assign(first=physical.mse.where(physical.lead.eq(1)),early5=physical.mse.where(physical.lead.le(5)),
                               late5=physical.mse.where(physical.lead.ge(16)))
    oracle_rows = []
    for (panel,rate),frame in pd.DataFrame(oracle).groupby(["panel","rate"]):
        a = coefficient(frame,"dot","energy")
        b = coefficient(frame,"window_mean_dot","window_mean_energy")
        d = coefficient(frame,"dynamic_dot","dynamic_energy")
        t = frame.groupby("file").mean(numeric_only=True).mean()
        oracle_rows.append(dict(panel=panel,rate=rate,best_bounded_clock_scale=a,best_bounded_mean_scale=b,best_bounded_motion_scale=d,
             best_clock_scale_mse=t.mse-2*a*t["dot"]+a*a*t.energy,
             best_split_scale_mse=t.mse-2*(b*t.window_mean_dot+d*t.dynamic_dot)+b*b*t.window_mean_energy+d*d*t.dynamic_energy))
    return pd.concat((physical,known,p),ignore_index=True),pd.DataFrame(oracle_rows)


def main(seeds):
    configure()
    torch.set_num_threads(4)
    data, folds, provenance = source()
    after, issued = training_source()
    plan = boundary_plan(data["old"]["rows"])
    joined, all_scores, receipts = [],[],{}
    for seed in seeds:
        folder = OUT/str(seed)
        folder.mkdir(exist_ok=True,parents=True)
        definition = folder/"definition.json"
        spec = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"CALIBRATION.md"),source=provenance,seed=seed,
                    parent=sha_file(FIT/str(seed)/"receipt.json"),scope=list(METHODS))
        if definition.is_file():
            logged = read_json(definition)
            if logged["code"]==ORIGINAL_TRAINER:
                spec["code"] = ORIGINAL_TRAINER
            assert logged==spec
        else:
            write(definition,spec)
        profile,fits = training_profile(seed,data["old"],after,folds,issued,plan,folder,sha_file(definition))
        weights = coefficients(profile)
        physical,oracle = evaluate(data,folds,seed,weights)
        profile.to_csv(folder/"crossfit_calibration_windows.csv",index=False)
        weights.to_csv(folder/"training_only_coefficients.csv",index=False)
        oracle.to_csv(folder/"held_oracle_diagnostic.csv",index=False)
        physical.to_csv(folder/"physical_leads.csv.gz",index=False,compression=GZIP)
        rec = folder/"receipt.json"
        write(rec,dict(definition=sha_file(definition),score_code=sha_file(__file__),fits=fits,updates=len(fits)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0,
                       products={n:sha_file(folder/n) for n in ("crossfit_calibration_windows.csv","training_only_coefficients.csv",
                                                                "held_oracle_diagnostic.csv","physical_leads.csv.gz")}))
        receipts[str(seed)] = sha_file(rec)
        joined.append(physical)
        all_scores.extend(score(physical,str(seed)))
    if len(seeds)>1:
        all_scores.extend(score(pd.concat(joined,ignore_index=True),"all"))
    dest = OUT/("_".join(map(str,seeds))+"-score")
    dest.mkdir(exist_ok=True,parents=True)
    output = pd.DataFrame(all_scores)
    output.to_csv(dest/"paired.csv",index=False)
    write(dest/"receipt.json",dict(code=sha_file(__file__),fits=receipts,products={"paired.csv":sha_file(dest/"paired.csv")},
                                 new_native_denoises=0,new_confirmation_opened=0))
    cols = ["seed_set","panel","arm","reference","effect_pct","group_lo","group_hi","candidate_mse","reference_mse"]
    print(output.query("rate==0 & metric=='mse'")[cols].round(7).to_string(index=False),flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds",type=int,nargs="+",default=[42])
    main(p.parse_args().seeds)
