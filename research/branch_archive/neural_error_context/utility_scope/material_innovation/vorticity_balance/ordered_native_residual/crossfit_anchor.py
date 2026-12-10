"""Issue the stronger zero-Native anchor with fold-local, original-file exclusions."""
from pathlib import Path

import pandas as pd
import torch

from acquire import CACHE, save
from acquire_poitiers import sha_file, write
from canonical_fields import configuration, source
from fit_coordinate import STEPS, fit, restore
from fit_density import OUT as DENSITY, matched_draws, prepared, training_source
from fit_signed_state import PURE
from prepare_density import ISSUED, TARGET
from run_innovations import read_json
from train_prefix import configure


ROOT = Path(__file__).resolve().parent
FOLDER = ROOT/"anchor"
SEED = 42
REFERENCE = DENSITY/str(SEED)
HEAD = "zero_native"


def locked_source():
    data, folds, observed_proof = source()
    more, issued = training_source()
    reference_note = REFERENCE/"receipt.json"
    base = read_json(reference_note)
    provenance = dict(source=observed_proof,density_fit=sha_file(reference_note),issue=sha_file(ISSUED),
                      future_targets=sha_file(TARGET))
    return data,folds,more,issued,base,provenance


def splits(old, folds):
    return {str(k):[sorted(set(old.iloc[v[0]].file))[j::3] for j in range(3)] for k,v in folds.items()}


@torch.no_grad()
def predict_bank(model, center, features, indices):
    return torch.cat([center[ids]+model(*(q[ids] for q in features),"parallel")[0]
                      for ids in (indices[i:i+8] for i in range(0,len(indices),8))]).cpu()


@torch.no_grad()
def predict_online(model, panel, ids):
    fields = []
    for j in range(0,len(ids),8):
        k = ids[j:j+8]
        c = panel["refs"][PURE][k]
        cue = configuration(panel,k,c,c,False,True)
        fields.append(c+model(*cue,"parallel")[0])
    return torch.cat(fields).cpu()


def positions(old, new, kept_old, kept_new):
    previous = {i:j for j,i in enumerate(old)}
    expanded = {i:j+len(old) for j,i in enumerate(new)}
    return [previous[i] for i in kept_old]+[expanded[i] for i in kept_new]


def read_anchor():
    rec = read_json(FOLDER/"receipt.json")
    p = CACHE/rec["cache"]
    assert sha_file(p)==rec["tensor"] and rec["definition"]==sha_file(FOLDER/"definition.json")
    return torch.load(p, map_location="cpu", weights_only=True), rec


def main():
    configure()
    torch.set_num_threads(4)
    data, folds, more, issued, prior, provenance = locked_source()
    old = data["old"]
    before = old["rows"]
    after = more["rows"]
    plan = splits(before,folds)
    FOLDER.mkdir(exist_ok=True)
    definition = FOLDER/"definition.json"
    note = dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PROTOCOL.md"),seed=SEED,source=provenance,
                original_file_exclusions=plan,steps=list(STEPS))
    if definition.exists():
        assert read_json(definition)==note
    else:
        write(definition,note)
    stamp = sha_file(definition)
    if (FOLDER/"receipt.json").is_file():
        read_anchor()
        return
    content, fits, diagnostics = {},{},[]
    for fold,(old_ids,held,center,_) in folds.items():
        v = issued[str(fold)]
        added_ids, new_centers = v["indices"],v["fields"].cuda()
        bank = prepared(old,more,old_ids,added_ids,center,new_centers,HEAD)
        c, features, y = bank
        candidates = pd.concat((before.iloc[old_ids],after.iloc[added_ids]),ignore_index=True)
        past = torch.full_like(c.cpu(),float("nan"))
        for subgroup, left_out in enumerate(plan[str(fold)]):
            keep_old = [i for i in old_ids if before.loc[i,"file"] not in left_out]
            keep_new = [i for i in added_ids if after.loc[i,"file"] not in left_out]
            keep = positions(old_ids,added_ids,keep_old,keep_new)
            test = candidates.index[candidates.file.isin(left_out)].tolist()
            assert set(keep).isdisjoint(test) and set(keep)|set(test)==set(range(len(candidates)))
            order = matched_draws(before,after,keep_old,keep_new,SEED+fold*11+subgroup)["added"]
            projected = [[keep[i] for i in batch] for batch in order]
            folder = FOLDER/str(fold)/str(subgroup)
            fit(bank,projected,HEAD,folder,stamp,SEED)
            fits[f"{fold}/{subgroup}"] = sha_file(folder/"receipt.json")
            net = restore(folder,STEPS[-1])
            future = predict_bank(net,c,features,test)
            assert torch.isnan(past[test]).all()
            past[test] = future
            print(fold,subgroup,len(left_out),"originals issued out of file",flush=True)
        assert past.isfinite().all()
        warm = REFERENCE/str(fold)/"added"/HEAD
        assert sha_file(warm/"receipt.json")==prior["fits"][f"{fold}/added/{HEAD}"]
        deployed = restore(warm,STEPS[-1])
        issued_old = predict_online(deployed,old,held)
        new_tests = dict(old=issued_old)
        if fold==0:
            panel = data["expanded"]
            new_tests["expanded"] = predict_online(deployed,panel,list(range(len(panel["x"]))))
        seen = predict_bank(deployed,c,features,list(range(len(c))))
        fields = [(past,"cross_fitted"),(seen,"same_fold_fitted"),(c.cpu(),"previous_history")]
        truth = y.cpu()
        for array,method in fields:
            sq = (array-truth).square().mean((1,2,3,4))
            fluct = array-truth
            fluct = (fluct-fluct.mean(2,keepdim=True)).square().mean((1,2,3,4))
            for j,r in enumerate(candidates.to_dict("records")):
                diagnostics.append(dict(fold=fold,method=method,file=r["file"],group=r["group"],rate=r["rate"],boundary=r["boundary"],
                    mse=sq[j].item(),dynamic=fluct[j].item(),subset="original" if j<len(old_ids) else "interior"))
        content[str(fold)] = dict(fit_old=old_ids,fit_new=added_ids,held_old=held,cross=past,seen=seen,evaluation=new_tests)
    dest = CACHE/f"dipred-ordered-anchor-{stamp[:20]}.pt"
    save(content,dest)
    log = FOLDER/"training_risk.csv"
    pd.DataFrame(diagnostics).to_csv(log,index=False)
    write(FOLDER/"receipt.json",dict(definition=stamp,cache=dest.name,tensor=sha_file(dest),fits=fits,
          training_risk=sha_file(log),updates=len(fits)*STEPS[-1],new_native_denoises=0,new_confirmation_opened=0))


if __name__=="__main__":
    main()
