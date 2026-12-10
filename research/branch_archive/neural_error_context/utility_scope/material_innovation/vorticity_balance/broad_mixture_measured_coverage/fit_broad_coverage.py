"""Run the matched source-breadth and source-dose comparison."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from acquire import CACHE
from acquire_poitiers import sha_file, write
from audit_free_increments import diagnostics
from collect_more_targets import OUT as TARGETS
from data_band import MatchedWindows
from density_model import ARMS, combine, predict, prepare
from fit_coverage_density import OUT as PRIOR, fit, load, normalized_weights
from fit_dictionary import BASIS, COVERAGE, EXPERTS, STEPS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_terminal import training_metadata
from hidden_cache import HiddenArchive, RECORD, tensor_keys
from issue_base_broad import NATIVE
from prepare_broad_context import OUT as CONTEXT, load_context
from ridge_data import FOLDS
from run_innovations import read_json
from score_components import checked
from score_external import GZIP
from state_model import issued
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"fits"
TREATMENTS = ("matched_dose","wide_dose")
ANCHOR_LABEL = "issued_experts"


def schedules(existing, added, old_order, quota, seed):
    keys = ["file","group","medium","rate"]
    index = len(existing)
    sources = pd.concat((existing,added),ignore_index=True)
    choices = {}
    for file,table in added.assign(id=np.arange(len(added))+index).groupby("file"):
        pairs = [v.sort_values("rate") for _,v in table.groupby("boundary")]
        assert all(rows.rate.tolist() == [1,2] for rows in pairs)
        choices[file] = [rows.id.to_list() for rows in pairs]
    options = []
    rng = np.random.default_rng(seed+11819)
    for step, draw in enumerate(old_order):
        pair = existing.iloc[draw]
        for j in range(0,len(pair),2):
            a,b = pair.iloc[j:j+2].itertuples(index=False)
            assert a.file == b.file and a.medium == b.medium and [a.rate,b.rate] == [1,2]
            if a.medium == "measured" and a.file in choices:
                possible = choices[a.file]
                options.append((step,j,possible[rng.integers(len(possible))]))
    assert len(options) > quota > 0
    narrow = set(rng.choice(len(options),size=quota,replace=False).tolist())
    modified = {k:[batch.copy() for batch in old_order] for k in TREATMENTS}
    for k,(step,slot,replacement) in enumerate(options):
        modified["wide_dose"][step][slot:slot+2] = replacement
        if k in narrow:
            modified["matched_dose"][step][slot:slot+2] = replacement
    audit = []
    for z,sparse in enumerate(old_order):
        before = existing.iloc[sparse]
        for name, program in modified.items():
            changed = sources.iloc[program[z]]
            assert before[keys].to_dict("records") == changed[keys].to_dict("records")
        for j, old_id in enumerate(sparse):
            row = before.iloc[j]
            limited = modified["matched_dose"][z][j]
            wide = modified["wide_dose"][z][j]
            if row.medium == "numerical":
                assert old_id == limited == wide
            if limited != old_id:
                assert limited == wide
            audit.append(dict(step=z+1,slot=j,file=row.file,group=row.group,medium=row.medium,rate=row.rate,
                              sparse_index=old_id,matched_index=limited,wide_index=wide,
                              sparse_boundary=row.boundary,matched_boundary=sources.iloc[limited].boundary,
                              wide_boundary=sources.iloc[wide].boundary))
    return modified,pd.DataFrame(audit)


def load_supervision():
    issue = verify(NATIVE)
    targets = verify(TARGETS)
    context = verify(CONTEXT)
    assert targets["issued"] == sha_file(NATIVE/"receipt.json")
    assert context["binding"]["input"] == sha_file(NATIVE/"receipt.json")
    assert targets["prior_frame_content_matches"] == 0 and context["additional_targets_read"] == 0
    assert not targets["deployable_cache_contains_targets"] and issue["future_targets_read"] == 0
    assert targets["new_confirmation_opened"] == context["new_confirmation_opened"] == 0
    path = CACHE/targets["cache"]
    assert sha_file(path) == targets["tensor"]
    data = torch.load(path,map_location="cpu",weights_only=False)
    assert set(data) == {"y","rows"} and len(data["y"]) == len(data["rows"]) == 240
    return data


def run(seed, smoke, arms):
    book = verify(CONTEXT)
    chosen = checked(CONTEXT,"source_roster.csv")
    supervise = load_supervision()
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    previous = PRIOR/"42"
    schedule_prior = checked(previous,"schedule.csv.gz")
    quota = schedule_prior.assign(change=schedule_prior.sparse_index.ne(schedule_prior.dense_index)
                                  ).groupby("fold").change.sum().astype(int)//2
    assert [quota.loc[i] for i in range(3)] == [217,226,254]
    normalized_prior = checked(previous,"source_scales.csv")
    out = OUT/str(seed)
    spec = out/"definition.json"
    plan = dict(code={k:sha_file(ROOT/k) for k in ("PROTOCOL.md",Path(__file__).name)},
                prior=sha_file(previous/"receipt.json"),context=sha_file(CONTEXT/"receipt.json"),
                targets=sha_file(TARGETS/"receipt.json"), archive=sha_file(RECORD/"receipt.json"),
                data=bank.provenance,expert=sha_file(EXPERTS/"receipt.json"),aux=sha_file(AUX/"receipt.json"),
                schedule=sha_file(COVERAGE/"receipt.json"),arms=list(arms),dose=list(TREATMENTS),seed=seed,
                steps=list(STEPS))
    if not smoke:
        out.mkdir(exist_ok=True,parents=True)
        if not spec.exists():
            write(spec,plan)
        assert read_json(spec) == plan
    raw, signed, ledger, norms, tags = [],[],[],[],{}
    for fold,hold in enumerate(FOLDS):
        item,y,order,held = batches(bank,archive,fold,coverage,basis,experts,held=not smoke)
        history,meta = training_metadata(bank,fold)
        dense, source_ids = load_context(fold,y.device)
        new_rows = chosen[chosen.fold.eq(fold)].reset_index(drop=True)
        assert new_rows.source_row.tolist() == source_ids
        new_reference = pd.DataFrame(supervise["rows"]).iloc[source_ids].reset_index(drop=True)
        keys = ["file","group","rate","boundary"]
        pd.testing.assert_frame_equal(new_rows[keys],new_reference[keys])
        assert set(new_rows.group).isdisjoint(hold)
        assert new_rows.forecast_sha256.tolist() == tensor_keys(dense.anchor)
        fixed = issued(item,torch.arange(len(y),device=y.device))
        support = auxiliary(fold,aux)
        bare = prepare(item,fixed,history,support)
        union = combine(bare,dense)
        targets = torch.cat((y,supervise["y"][source_ids].to(y.device)))
        all_meta = pd.concat((meta,new_rows),ignore_index=True)
        weights, scalars = normalized_weights(meta,all_meta,fixed,y)
        previous_scale = normalized_prior[normalized_prior.fold.eq(fold)].set_index(
            ["medium","rate"]).anchor_mse
        np.testing.assert_allclose(scalars,previous_scale.reindex(scalars.index),rtol=3e-5,atol=1e-8)
        sparse_program = schedule_prior[schedule_prior.fold.eq(fold)].sparse_index.to_numpy().reshape(480,8)
        assert np.array_equal(sparse_program,np.asarray(order))
        schedules_, rows = schedules(meta,new_rows,order,quota.loc[fold],seed+fold)
        ledger.append(rows.assign(fold=fold))
        norms.append(scalars.rename("anchor_mse").reset_index().assign(fold=fold))
        exposure = rows.wide_index.ne(rows.sparse_index).sum()
        print(f"Fold {fold}: {2*quota.loc[fold]} matched-dose and {exposure} wide-dose "
              f"replacements; {book['folds'][str(fold)]['originals']} added originals",flush=True)
        if smoke:
            for arm in arms:
                fit(None,union,targets,weights,schedules_["wide_dose"][:5],[],arm,seed,None)
            return
        evaluate = [(panel,prepare(legal,p,panel.data["x"],support),p) for panel,legal,p in held]
        for panel,_,p in evaluate:
            records(raw,panel,fold,ANCHOR_LABEL,0,seed,p.cpu())
        for name in TREATMENTS:
            for arm in arms:
                path = out/str(fold)/name/arm
                fit(path,union,targets,weights,schedules_[name],evaluate,arm,seed,sha_file(spec))
                tags[f"{fold}/{name}/{arm}"] = sha_file(path/"receipt.json")
                label = f"{name}_{arm}"
                for step in STEPS:
                    corrector = load(path,step)
                    for panel,inputs,p in evaluate:
                        field,increment = predict(corrector,inputs,arm)
                        records(raw,panel,fold,label,step,seed,field.cpu())
                        if step == STEPS[-1]:
                            diagnostics(signed,panel,label,fold,panel.data["y"]-p,increment)
                print(f"Fold {fold} {label} seed {seed} finished",flush=True)
    values = with_columns(pd.DataFrame(raw))
    key = ["scope","fold","file","rate","boundary","seed","checkpoint","arm"]
    assert not values.duplicated(key+["lead"]).any() and values.groupby(key).lead.nunique().eq(20).all()
    values.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(signed,ignore_index=True).assign(seed=seed,checkpoint=480).to_csv(
        out/"signed_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(ledger,ignore_index=True).to_csv(out/"schedule.csv.gz",index=False,compression=GZIP)
    pd.concat(norms,ignore_index=True).to_csv(out/"source_scales.csv",index=False)
    save_receipt(out,"receipt.json",definition=sha_file(spec),fits=tags,updates=len(tags)*480,
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=(42,7,109),default=42)
    cli.add_argument("--smoke",action="store_true")
    options = cli.parse_args()
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run(options.seed,options.smoke,ARMS)
