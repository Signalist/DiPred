"""Match explicit Native masking to zero Native in the entire private-state pipeline."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from build_direct_oof import OUT as GROUPS
from fit_horizon_state import add_rows, fixed_forecast, open_cache, save_receipt
from fit_initial_seed import train as train_seed, restore as load_seed, prediction as issue_seed
from fit_measured_scope import STEPS, format_inputs, with_columns
import fit_operator
from fit_private import ROOT, OUT as PRIVATE, load, pack, predict, train
from fit_signed_state import inputs
from fit_strict_initial import OUT as STRICT
from fit_strict_support import strict_panels
from initial_inputs import KEYS, fields, fold, inner_draws, observed, sources
from initial_seed import features as seed_features
from physical_scores import fit_scores
from regime_data import HISTORY
from replicate_middle_direct import draws
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from score_horizon import interval_raw

OUT = ROOT / "native_route"
ARM = "parallel_seed"
SEED = 42


def masked(cues):
    basis, drive, local, seed, motion, rate = cues
    basis = basis.clone()
    drive = drive.clone()
    basis[:, 1] = 0
    drive[:, 8:10] = 0
    assert not basis[:, 1].any() and not drive[:, 8:10].any()
    return basis, drive, local, seed, motion, rate


def source_record(p, cache):
    assert sha_file(STRICT / p / "receipt.json") == cache["fits"][p]
    return STRICT / p


def centers(f, raw_train, raw_test, donor, added, selected, bank, definition, fit_id):
    info = read_json(STRICT / "receipt.json")
    order_groups = selected[selected.fold.eq(f)].set_index("group").inner
    assigned = raw_train["rows"].group.map(order_groups)
    older = donor["rows"].group.map(order_groups)
    assert assigned.notna().all() and older.notna().all()
    legal = format_inputs(raw_train, "motion")
    x = observed(raw_train, bank)
    strict_d = torch.empty_like(raw_train["y"], device="cpu")
    strict_z = torch.empty_like(strict_d[:, :, 0])
    for i in (0, 1, 2):
        path = source_record(f"{f}/inner_motion/{i}", info)
        direct = fit_operator.predict(fit_operator.restore(path, 480), legal, list(range(len(x))), "solve_aligned")
        held = np.flatnonzero(assigned.to_numpy()==i).tolist()
        source = np.flatnonzero(older.to_numpy()!=i).tolist()
        order = inner_draws(donor, added, f, source)
        seen = {idx for row in order for idx in row}
        assert set(held).isdisjoint(seen)
        assert set(raw_train["rows"].iloc[held].group).isdisjoint(raw_train["rows"].iloc[sorted(seen)].group)
        shape = seed_features(raw_train, x, direct.cuda(), 48200 + f)
        tag = f"{f}/first_inner_{i}"
        out = OUT / tag
        train_seed(out, shape, direct[:, :, 0].cuda(), raw_train["y"][:, :, 0], order,
                   "seed_history_query", SEED, definition)
        fit_id[tag] = sha_file(out / "receipt.json")
        pred = issue_seed(load_seed(out,480), tuple(a[held] for a in shape), "seed_history_query")
        strict_d[held],strict_z[held] = direct[held],pred
        print(f, i, "strict zero-Native OOF initial state issued", flush=True)
    frozen = fit_operator.restore(source_record(f"{f}/strict_motion",info),480)
    d = fit_operator.predict(frozen,format_inputs(raw_test,"motion"),list(range(len(raw_test["rows"]))),"solve_aligned")
    first = load_seed(source_record(f"{f}/strict_seed_signed",info),480)
    z = issue_seed(first,seed_features(raw_test,observed(raw_test,bank),d.cuda(),27890+f),"seed_history_query")
    return strict_d.cuda(),strict_z.cuda(),d.cuda(),z.cuda()


def run():
    p, groups, middle, evidence=sources()
    bank=fields((*p.values(),middle))
    pure=strict_panels(p)
    pure_middle=strict_panels(dict(added=middle))["added"]
    admitted=open_cache()
    splits=checked(GROUPS,"nested_groups.csv")
    valid=checked(STRICT,"physical_leads.csv.gz").query("checkpoint==480 and arm=='strict_seed_signed'")
    path=OUT/"definition.json"
    meta=dict(code=sha_file(__file__),model=sha_file(ROOT/"private_state.py"),
              protocol=sha_file(OUT/"PROTOCOL.md"),strict_models=sha_file(STRICT/"receipt.json"),
              native_models=sha_file(PRIVATE/"main/42/receipt.json"),split=sha_file(GROUPS/"receipt.json"),
              archive=evidence,seed=SEED,steps=list(STEPS))
    if not path.exists():
        write(path,meta)
    assert read_json(path)==meta
    rows,fits=[],{}
    for f,held in enumerate(groups):
        a,b,ds,panel,ts,ids,scope=fold(p,held,middle,f)
        pa,pb,strict_train,_,strict_test,_,strict_scope=fold(pure,held,pure_middle,f)
        assert scope==strict_scope
        assert ds["rows"][KEYS].equals(strict_train["rows"][KEYS]) and ts["rows"][KEYS].equals(strict_test["rows"][KEYS])
        for part in (strict_train,strict_test):
            assert torch.equal(part["refs"]["native"],part["refs"][HISTORY])
            assert not part["features"][-1][:,8:10].any()
        v=admitted["folds"][f]
        assert v["train_rows"]==ds["rows"][KEYS].to_dict("records") and v["outer_rows"]==ts["rows"][KEYS].to_dict("records")
        d,w,z,u=(v[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        strict_d,strict_z,strict_w,strict_u=centers(f,strict_train,strict_test,pa,pb,splits,bank,sha_file(path),fits)
        order=draws(a,b,f,SEED)
        assert order==read_json(PRIVATE/f"main/{SEED}/{f}/{ARM}/order.json")==draws(pa,pb,f,SEED)
        actual=inputs(panel,ids)
        add_rows(rows,actual,[("strict_fixed",0,strict_w),("strict_seed_only",0,fixed_forecast(strict_w,strict_u))],scope,SEED,f)
        for variant,source,test,train_point,train_seed_value,point,init in (
            ("head_native_mask",ds,ts,d,z,w,u),("strict_private",strict_train,strict_test,strict_d,strict_z,strict_w,strict_u),
        ):
            learned=masked(pack(source,bank,train_point,train_seed_value))
            predict_input=masked(pack(test,bank,point,init))
            base=fixed_forecast(train_point,train_seed_value)
            comparison=fixed_forecast(point,init).cpu()
            key=f"{f}/{variant}"
            shard=OUT/key
            shard.mkdir(exist_ok=True,parents=True)
            train(shard,learned,base,source["y"],order,ARM,SEED,sha_file(path))
            fits[key]=sha_file(shard/"receipt.json")
            for step in STEPS:
                delta,_=predict(load(shard,step),predict_input,ARM)
                forecast=comparison+delta
                assert torch.equal(forecast[:,:,0],comparison[:,:,0])
                add_rows(rows,actual,[(variant,step,forecast)],scope,SEED,f)
            print(f,variant,"Native path comparison evaluated",flush=True)
    raw=with_columns(pd.DataFrame(rows))
    keys=["scope","file","boundary","rate","lead"]
    parity=valid.merge(raw.query("arm=='strict_seed_only'"),on=keys,validate="one_to_one")
    assert len(parity)==len(valid) and (parity.mse_x-parity.mse_y).abs().max()<1e-8
    baseline=checked(PRIVATE/"main/42","physical_leads.csv.gz")
    pairs=(("parallel_seed","head_native_mask"),("parallel_seed","strict_private"),
           ("head_native_mask","strict_private"),("strict_private","strict_seed_only"),
           ("parallel_seed","seed_only"),("seed_only","strict_seed_only"),("fixed_motion","strict_fixed"))
    detailed=pd.concat((raw,baseline),ignore_index=True)
    fit_scores(detailed,pairs,STEPS).to_csv(OUT/"paired.csv",index=False)
    interval_raw(detailed,pairs).to_csv(OUT/"interval_paired.csv",index=False)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(OUT,"receipt.json",definition=sha_file(path),fits=fits,updates=len(fits)*STEPS[-1],
                 strict_seed_previous_parity=float((parity.mse_x-parity.mse_y).abs().max()),
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    run()
