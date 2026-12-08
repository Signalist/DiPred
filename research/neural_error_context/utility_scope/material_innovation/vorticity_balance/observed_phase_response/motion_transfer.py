"""Measure explicit local motion adaptation on two legally issued centers."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand
from episode_model import coarse
from fit_age_probe import source_observation
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE, source_records
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from phase_response import AGES_04, cells, field_from_cells, issue, prefixes, unit
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_response import OUT as OBSERVED, ROOT
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from support_age import estimate, physical_history
from train_prefix import configure

OUT = ROOT/"motion_transfer"
CENTERS = (BASE,"auxiliary_aligned")
ARMS = ("local_motion","reflected_local_motion","window_motion","global_motion")


def legal_actions(short,x,rate,anchor):
    known = coarse(physical_history(x,rate))
    early,observed,last,_ = estimate(short,known,AGES_04,1)
    estimates = cells((observed-early).double())
    direction = unit(cells((early-last).double()))
    coefficient = (estimates*direction).sum(-1).mean(dim=1)
    path = coarse(torch.cat((x,anchor),dim=2))
    horizon = torch.arange(20,40,device=x.device)
    lag = (2/rate).long()
    offsets = torch.arange(5,0,-1,device=x.device)
    ids = horizon[None,:,None] - lag[:,None,None]*offsets
    assert (ids<horizon[None,:,None]).all() and int(ids.min())>=0
    src = prefixes(path,ids)
    point = issue(short,src)
    velocity = (point-src[:,:,:,-1].transpose(1,2)).double()
    future = unit(cells(velocity))
    shifts = (
        future*coefficient[:,None,:,:,None],
        future*coefficient.flip(-1)[:,None,:,:,None],
        future*coefficient.mean((1,2))[:,None,None,None,None],
        cells(velocity),
    )
    coarse_anchor = coarse(anchor)
    other = anchor+expand(point-coarse_anchor)
    torch.testing.assert_close(coarse(other),point,rtol=4e-6,atol=2e-7)
    controls = {k:expand(field_from_cells(z)).to(anchor) for k,z in zip(ARMS,shifts)}
    return {BASE:anchor,"auxiliary_aligned":other},controls


def moments(meta,centers,actions,target):
    axes = (1,2,3,4)
    rows = []
    for name,point in centers.items():
        error = (target-point).double()
        for label,delta in actions.items():
            d = delta.double()
            rows.append(meta[KEYS].assign(medium=meta.medium,center=name,arm=label,
                base_mse=error.square().mean(axes).cpu().numpy(),
                alignment=(2*error*d).mean(axes).cpu().numpy(),
                power=d.square().mean(axes).cpu().numpy()))
    return pd.concat(rows,ignore_index=True)


def scale_from_source(rows):
    levels = ["medium","center","arm"]
    a = rows.groupby([*levels,"file"])[["alignment","power"]].mean().groupby(level=levels).mean()
    factor = (.5*a.alignment/a.power.clip(lower=1e-22)).clip(-2,2)
    return a.assign(multiplier=factor).reset_index()


def corrections(centers,actions,meta,scales):
    result = {}
    index = scales.set_index(["center","arm","medium"]).multiplier
    for center, point in centers.items():
        result[center] = point
        for arm,displacement in actions.items():
            values = [index.loc[(center,arm,v)] for v in meta.medium]
            factor = point.new_tensor(values)[:,None,None,None,None]
            result[f"{center}_{arm}"] = point+factor*displacement
    return result


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    old = DRIVEN/"42_240"
    previous = checked(old,"physical_leads.csv.gz")
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    archive,dataset = HiddenArchive(),MatchedWindows()
    refs,identities = reference_receipts()
    combo = weights()
    setup = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    note = OUT/"definition.json"
    write(note,dict(code=sha_file(__file__),protocol=sha_file(ROOT/"MOTION_TRANSFER_PROTOCOL.md"),
                    data=dataset.provenance,baselines=identities,observed=sha_file(OBSERVED/"receipt.json"),
                    native=sha_file(RECORD/"receipt.json"),auxiliary=sha_file(AUX/"receipt.json")))
    tests,training,parameters,utility = [],[],[],[]
    for fold in range(len(FOLDS)):
        state = Fold(fold,dataset.fold(fold))
        item,truth,_,panels = batches(state,archive,fold,*setup[:3])
        frozen = FrozenReference(fold,refs)
        short = auxiliary(fold,setup[3])["forward"]
        legal,meta = training_inputs(state,fold,archive,item,truth,frozen.replay(item)[1],combo,short)
        x = source_observation(state,roster[roster.fold.eq(fold)],meta)
        issued,action = legal_actions(short,x,x.new_tensor(meta.rate.to_numpy()),legal.anchor)
        source = moments(meta,issued,action,truth)
        estimate_scale = scale_from_source(source).assign(fold=fold)
        parameters.append(estimate_scale)
        utility.append(source.assign(split="source"))
        for name,v in corrections(issued,action,meta,estimate_scale).items():
            training.append(source_records(meta,v,truth,legal.anchor,name,1))
        for panel,packet,expert in panels:
            if panel.scope not in SCOPES:
                continue
            p = expert if panel.scope==SCOPES[0] else frozen.replay(packet)[1]
            case,_,rows = evaluation_inputs(panel,packet,fold,p,combo,archive,short)
            assert set(rows.input_sha256).isdisjoint(meta.input_sha256)
            x = panel.data["x"]
            centers,actions = legal_actions(short,x,x.new_tensor(rows.rate.to_numpy()),case.anchor)
            for name,field in corrections(centers,actions,rows,estimate_scale).items():
                step = 0 if name in CENTERS else 1
                records(tests,panel,fold,name,step,42,field.cpu())
            utility.append(moments(rows,centers,actions,panel.data["y"]).assign(split="held"))
        print(f"Fold {fold}: same adapted motion scored at both physical centers.",flush=True)
    raw = with_columns(pd.DataFrame(tests))
    anchor_parity(raw,previous,BASE,BASE)
    compare = [("auxiliary_aligned",BASE)]
    for center in CENTERS:
        compare.extend((f"{center}_{a}",b) for a in ARMS for b in sorted({center,BASE}))
        compare.extend((f"{center}_{ARMS[0]}",f"{center}_{a}") for a in ARMS[1:])
    scores = fit_scores(raw,compare,(1,))
    scores.to_csv(OUT/"paired.csv",index=False)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(training,ignore_index=True).to_csv(OUT/"source_mse.csv.gz",index=False,compression=GZIP)
    pd.concat(utility,ignore_index=True).to_csv(OUT/"raw_action_statistics.csv.gz",index=False,compression=GZIP)
    pd.concat(parameters,ignore_index=True).to_csv(OUT/"source_multipliers.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(note),matched_action_across_centers=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
