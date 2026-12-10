"""Separate measured temporal coverage from observed-error direction with matched training."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file,write
from build_direct_oof import OUT as DIRECT,data_source,fold_data
from coupled_state import inputs as coupled_features
from episode_data import Support
import fit_operator
from fit_measured_scope import OUT as BASE,STEPS,combine,design,format_inputs,part,with_columns
from fit_coupling import OUT as ENDPOINT_FIT,decompose,prediction,restore,train
from fit_signed_state import inputs,readouts,schedule
from issue_middle_source import ANCHORS,BOUNDARIES,ISSUE,TARGET,checked
from physical_scores import fit_scores
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from score_components import checked as table
from score_external import GZIP
from verify_middle_content import CONTENT

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"coverage"
SEED = 42
BASE_KEYS = ["file","group","boundary","rate"]
MODES = ("node_signed","node_motion")


def match_orders(source,middle,fold):
    ids = {(r.file,r.boundary,r.rate):i+len(source["rows"]) for i,r in enumerate(middle["rows"].itertuples())}
    fresh_files = set(middle["rows"].file)
    substitute = {38:BOUNDARIES[0],956:BOUNDARIES[1]}
    mapping = {}
    for i,r in enumerate(source["rows"].itertuples()):
        if r.file in fresh_files:
            mapping[i] = ids[r.file,substitute[r.boundary],r.rate]
    assert set(mapping.values())==set(ids.values()) and len(mapping)==len(ids)
    order = schedule(source,list(range(len(source["rows"]))),SEED+fold)
    rng = np.random.default_rng(41935+fold)
    fixed,current,mixed = [],[],[]
    rows = pd.concat((source["rows"],middle["rows"]),ignore_index=True)
    for batch in order:
        one,two = [],[]
        for pair in zip(batch[::2],batch[1::2]):
            replace = [mapping.get(i,i) for i in pair]
            one.extend(replace)
            two.extend(replace if rng.integers(2) else pair)
        for candidate in (one,two):
            assert rows.iloc[candidate][["file","rate"]].reset_index(drop=True).equals(
                rows.iloc[batch][["file","rate"]].reset_index(drop=True))
            assert all(rows.iloc[candidate[k:k+2]].boundary.nunique()==1 for k in range(0,len(candidate),2))
        fixed.append(batch)
        current.append(one)
        mixed.append(two)
    return {"endpoint":fixed,"middle":current,"mixed":mixed}


def from_inner(middle,fold,definition,group_tags):
    held = middle["rows"].group.map(group_tags)
    assert held.notna().all()
    prediction = torch.empty_like(middle["c"],device="cpu")
    for inner in (0,1,2):
        key = f"{fold}/{inner}"
        folder = DIRECT/key
        assert sha_file(folder/"receipt.json")==definition["models"][key]
        model = fit_operator.restore(folder,480)
        use = np.flatnonzero(held.to_numpy()==inner).tolist()
        assert use
        prediction[use] = fit_operator.predict(model,middle,use,"solve_blank")
    assert prediction.isfinite().all()
    return prediction


def run():
    verified = read_json(CONTENT)
    assert verified["unique_vector_frames"]==3600 and verified["targets"]==sha_file(TARGET)
    assert verified["issue"]==sha_file(ISSUE) and verified["anchors"]==sha_file(ANCHORS)
    packages,groups,provenance = data_source()
    issued,center,labeled = (checked(p) for p in (ISSUE,ANCHORS,TARGET))
    assert issued["rows"]==center["rows"]==labeled["rows"]
    middle_sample = dict(x=issued["x"],refs=issued["refs"],rows=pd.DataFrame(issued["rows"]),y=labeled["y"])
    design(middle_sample,center["anchors"],Support())
    direct = read_json(DIRECT/"receipt.json")
    cache = CACHE/direct["pack"]
    assert sha_file(cache)==direct["pack_sha256"] and direct["no_stored_future_targets"]
    earlier = torch.load(cache,map_location="cpu",weights_only=True)
    groups_for_source = table(DIRECT,"nested_groups.csv")
    base_end = ENDPOINT_FIT/str(SEED)
    endpoint = read_json(base_end/"receipt.json")
    OUT.mkdir(exist_ok=True)
    lock = OUT/"definition.json"
    seal = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"COVERAGE_PROTOCOL.md"),
                coupled=sha_file(ROOT/"fit_coupling.py"),original=sha_file(base_end/"receipt.json"),
                modalities=provenance,new_source=sha_file(TARGET),content=sha_file(CONTENT),anchors=sha_file(ANCHORS),issued=sha_file(ISSUE),
                direct=sha_file(DIRECT/"receipt.json"),steps=list(STEPS),modes=list(MODES),seed=SEED)
    if not lock.exists():
        write(lock,seal)
    assert read_json(lock)==seal
    scores,components,roster,checks,fits = [],[],[],[],{}
    for fold,held in enumerate(groups):
        original,test,legal,ids,scope = fold_data(packages,held,fold)
        key = earlier["folds"][fold]
        assert key["source"]==original["rows"][BASE_KEYS].to_dict("records")
        assert key["outer"]==legal["rows"][BASE_KEYS].to_dict("records")
        chosen,_ = fold_arrays(middle_sample["rows"].to_dict("records"),held)
        medium = part(middle_sample,chosen,fold if fold<len(FOLDS) else 0)
        assert set(medium["rows"].group).isdisjoint(held)
        assert set(medium["rows"].file).isdisjoint(legal["rows"].file)
        tags = groups_for_source[groups_for_source.fold.eq(fold)].set_index("group").inner
        proposal = from_inner(medium,fold,direct,tags)
        whole = combine(original,medium)
        fixed = torch.cat((key["source_issue"],proposal))
        d = key["outer_issue"]
        orders = match_orders(original,medium,fold)
        book = original["rows"][BASE_KEYS].assign(pool="old")
        additions = medium["rows"][BASE_KEYS].assign(pool="middle")
        roster.append(pd.concat((book,additions),ignore_index=True).assign(fold=fold,scope=scope))
        for arm in MODES:
            tag = f"{fold}/{arm}"
            assert sha_file(base_end/tag/"receipt.json")==endpoint["fits"][tag]
            assert read_json(base_end/tag/"order.json")==orders["endpoint"]
        effective = {k:sorted({i for show in v for i in show}) for k,v in orders.items()}
        working = coupled_features(whole,fixed.cuda())
        eval_legal = coupled_features(legal,d.cuda())
        case = inputs(test,ids)
        for origin in ("middle","mixed"):
            for arm in MODES:
                tag = f"{fold}/{origin}/{arm}"
                path = OUT/tag
                train(path,working,fixed.cuda(),whole["y"],orders[origin],arm,SEED,sha_file(lock))
                fits[tag] = sha_file(path/"receipt.json")
                name = f"{origin}_{arm}"
                for step in STEPS:
                    model = restore(path,step)
                    value,numeric = prediction(model,eval_legal,arm)
                    checks.extend(dict(v,fold=fold,arm=name,checkpoint=step) for v in numeric)
                    scores.extend(dict(r,scope=scope) for r in readouts(case,d+value,name,step,SEED,"measured",fold))
                    components.extend(decompose(case,d,value,name,fold,SEED,scope,step,"outer"))
                    if step==STEPS[-1]:
                        in_train = effective[origin]
                        subset = tuple(v[in_train] for v in working)
                        change,_ = prediction(model,subset,arm)
                        actual = inputs(whole,in_train)
                        components.extend(decompose(actual,fixed[in_train],change,name,fold,SEED,scope,step,"fit"))
                print(fold,origin,arm,"coverage training complete",flush=True)
        fit_operator.STEPS=STEPS
        for arm,method in (("mixed_direct_blank","solve_blank"),("mixed_direct_motion","solve_aligned")):
            train_data = format_inputs(whole,"motion") if arm.endswith("motion") else whole
            test_data = format_inputs(legal,"motion") if arm.endswith("motion") else legal
            tag = f"{fold}/{arm}"
            path = OUT/tag
            fit_operator.train_model(train_data,method,SEED,orders["mixed"],path,sha_file(lock),False)
            fits[tag] = sha_file(path/"receipt.json")
            for step in STEPS:
                value = fit_operator.predict(fit_operator.restore(path,step),test_data,list(range(len(d))),method)
                scores.extend(dict(r,scope=scope) for r in readouts(case,value,arm,step,SEED,"measured",fold))
            print(fold,arm,"equal-data direct competitor complete",flush=True)
    physical = with_columns(pd.DataFrame(scores))
    names = ["scope","file","boundary","rate","arm","checkpoint"]
    assert not physical.duplicated(names+["lead"]).any() and physical.groupby(names).lead.nunique().eq(20).all()
    raw = table(base_end,"physical_leads.csv.gz")
    raw = raw[raw.arm.isin((*MODES,"fixed_direct"))].replace({"arm":{k:f"endpoint_{k}" for k in MODES}})
    direct_scores = table(BASE/"42","physical_leads.csv.gz")
    direct_scores = direct_scores.query("arm in ['expanded_signed','expanded_motion','native','simple_refit'] & checkpoint in [0,480]")
    refs = ("fixed_direct","mixed_direct_blank","mixed_direct_motion","expanded_motion","expanded_signed","native","simple_refit")
    pairs = [("mixed_node_signed",r) for r in (*refs,"middle_node_signed","mixed_node_motion")]
    pairs += [(f"{origin}_{arm}",f"endpoint_{arm}") for origin in ("middle","mixed") for arm in MODES]
    pairs += [("middle_node_signed","middle_node_motion"),("mixed_node_motion","mixed_direct_motion")]
    pairs += [(a,b) for a in ("mixed_direct_blank","mixed_direct_motion") for b in ("fixed_direct","expanded_motion")]
    full = pd.concat((physical,raw,direct_scores),ignore_index=True)
    paired = fit_scores(full,pairs,STEPS)
    products = {"physical_leads.csv.gz":physical,"paired.csv":paired,"training_roster.csv":pd.concat(roster),
                "numeric_state.csv":pd.DataFrame(checks),"alignment.csv.gz":pd.DataFrame(components)}
    for name,value in products.items():
        value.to_csv(OUT/name,index=False,compression=GZIP if name.endswith(".gz") else None)
    write(OUT/"receipt.json",dict(definition=sha_file(lock),fits=fits,updates=len(fits)*STEPS[-1],
          new_native_denoises=0,new_confirmation_opened=0,products={k:sha_file(OUT/k) for k in products}))
    print(paired.query("metric=='mse'&checkpoint==480&view=='full'&rate==0")[
        ["scope","arm","reference","effect_pct","file_lo","file_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    run()
