"""Measure actual 20-frame residuals under explicitly isolated prefix supply."""

from fit_driven import BASE, OUT as DRIVEN, evaluation_inputs, training_inputs

import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from aux_pair import observed_inputs, pair_errors
from boundary_edges import Fold
from data_band import MatchedWindows
from edge_state import expand
from episode_model import coarse
from fit_age_probe import source_observation
from fit_aux_pair import ARMS as AUX_MODELS, OUT as AUX_FIT, ROOT, load
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_edges import OUT as EDGE
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from frozen_blend import weights
from frozen_reference import FrozenReference, reference_receipts
from hidden_cache import RECORD, HiddenArchive
from phase_response import cells, field_from_cells, issue, prefixes, unit
from physical_fields import KEYS, SCOPES
from physical_scores import fit_scores
from probe_pair_transfer import OUT as OBSERVED
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"prefix_diagnostic"
MODES = ("issued","offline_last","offline_prefix")


def inner(a,b):
    return (a*b).sum(-1,keepdim=True)


def transverse(motion,difference):
    d = unit(cells(difference))
    v = cells(motion)
    return unit(v-inner(v,d)*d)


def local_coefficient(models,x,rates):
    _,prefix,target = observed_inputs(x,rates)
    a,b,_,_,_,gap,residual = pair_errors(models,prefix,target)
    velocity = .5*(a+b)-prefix[:,:,:,-1].transpose(1,2).double()
    basis = transverse(velocity,gap)
    return inner(residual,basis).mean(1)


def packet_indices(x,rate):
    lead = torch.arange(20,40,device=x.device)
    offset = torch.arange(5,0,-1,device=x.device)
    lag = (2/rate).long()
    ids = lead[None,:,None]-lag[:,None,None]*offset
    assert int(ids.min())>=0 and (ids<lead[None,:,None]).all()
    return ids


def make_supplies(x,anchor,rate,offline_truth):
    ids = packet_indices(x,rate)
    legal = prefixes(coarse(torch.cat((x,anchor),dim=2)),ids)
    if offline_truth is None:
        return {"issued":legal}
    oracle = prefixes(coarse(torch.cat((x,offline_truth),dim=2)),ids)
    # Replace only the latest supplied value. Any supplied real observations already match.
    last_only = torch.cat((legal[:,:,:,:-1],oracle[:,:,:,-1:]),dim=3)
    return {"issued":legal,"offline_last":last_only,"offline_prefix":oracle}


def signal(models,x,rate,anchor,offline_truth=None):
    coefficient = local_coefficient(models,x,rate)
    base = coarse(anchor)
    result = {}
    for mode,packet in make_supplies(x,anchor,rate,offline_truth).items():
        f,g = [issue(model,packet).double() for model in models]
        midpoint,diff = .5*(f+g),.5*(g-f)
        last = packet[:,:,:,-1].transpose(1,2).double()
        vector = transverse(midpoint-last,diff)
        center = anchor+expand(midpoint.to(anchor)-base)
        persist = anchor+expand(last.to(anchor)-base)
        marked = expand(field_from_cells(vector*coefficient[:,None])).to(anchor)
        result[mode] = (center,persist,marked,vector)
    return result


@torch.inference_mode()
def audit(models,x,rate,anchor,truth):
    lead = 11
    changed = truth.clone()
    changed[:,:,lead:] += .29
    entire = make_supplies(x,anchor,rate,truth)
    modified = make_supplies(x,anchor,rate,changed)
    for mode,z in entire.items():
        actual = [issue(net,z) for net in models]
        alternate = [issue(net,modified[mode]) for net in models]
        for a,b in zip(actual,alternate):
            torch.testing.assert_close(a[:,:,:lead+1],b[:,:,:lead+1],rtol=0,atol=0)
            if mode!="issued":
                assert not torch.equal(a[:,:,lead+2:],b[:,:,lead+2:])
            else:
                assert torch.equal(a,b)


def fit_legal_scale(prediction,y,meta):
    center,_,action,_ = prediction["issued"]
    e = y.double()-center.double()
    d = action.double()
    dims = (1,2,3,4)
    moment = meta[["medium","file"]].assign(alignment=(2*e*d).mean(dims).cpu().numpy(),
                                            power=d.square().mean(dims).cpu().numpy())
    file_mean = moment.groupby(["medium","file"])[["alignment","power"]].mean().groupby(level=0).mean()
    result = file_mean.assign(multiplier=(.5*file_mean.alignment/file_mean.power.clip(lower=1e-28)).clip(-2,2))
    return result


def outputs(panel,rows,fold,anchor,modes,scales,table,diagnostics):
    factor = anchor.new_tensor([scales.loc[m,"multiplier"] for m in rows.medium])[:,None,None,None,None]
    records(table,panel,fold,BASE,0,42,anchor.cpu())
    y = panel.data["y"]
    trajectory_keys = rows[KEYS].assign(scope=panel.scope,medium=rows.medium)
    for mode,(center,persist,action,direction) in modes.items():
        updated = center+factor*action
        for kind,point,step in (("auxiliary",center,0),("persist",persist,0),("adapted",updated,1)):
            records(table,panel,fold,f"{mode}_{kind}",step,42,point.cpu())
        v = cells(coarse(y.double()-center.double()))
        projection = inner(v,direction).square().sum((1,2,3,4)) * 16
        actual = (y.double()-center.double()).square().sum((1,2,3,4))
        d = action.double()
        diagnostics.append(trajectory_keys.assign(mode=mode,projection_pct=(100*projection/actual).cpu().numpy(),
             action_power=d.square().mean((1,2,3,4)).cpu().numpy(),
             alignment=(2*(y.double()-center.double())*d).mean((1,2,3,4)).cpu().numpy()))


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    setup = [verify(p) for p in (COVERAGE,BASIS,EXPERTS,AUX)]
    roster = checked(EDGE/"42","roster.csv.gz").query('split=="source"')
    old = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    bank,cache = MatchedWindows(),HiddenArchive()
    identity,hashes = reference_receipts()
    blend = weights()
    definition = OUT/"definition.json"
    write(definition,dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PREFIX_DIAGNOSTIC.md"),
                          data=bank.provenance,issue=sha_file(RECORD/"receipt.json"),
                          references=hashes,auxiliary=sha_file(AUX_FIT/"receipt.json"),
                          prequential=sha_file(OBSERVED/"receipt.json"),offline_only=list(MODES[1:])))
    rows,statistics,scales = [],[],[]
    for fold in range(len(FOLDS)):
        state = Fold(fold,bank.fold(fold))
        packet,target,_,panels = batches(state,cache,fold,*setup[:3])
        reference = FrozenReference(fold,identity)
        old_aux = auxiliary(fold,setup[3])["forward"]
        aux = [load(fold,name) for name in AUX_MODELS]
        fixed,meta = training_inputs(state,fold,cache,packet,target,reference.replay(packet)[1],blend,old_aux)
        past = source_observation(state,roster[roster.fold.eq(fold)],meta)
        pack = signal(aux,past,past.new_tensor(meta.rate.to_numpy()),fixed.anchor)
        calibration = fit_legal_scale(pack,target,meta)
        scales.append(calibration.reset_index().assign(fold=fold))
        for panel,item,expert in panels:
            if panel.scope not in SCOPES:
                continue
            p = expert if panel.scope==SCOPES[0] else reference.replay(item)[1]
            fixed,_,test = evaluation_inputs(panel,item,fold,p,blend,cache,old_aux)
            assert set(meta.input_sha256).isdisjoint(test.input_sha256)
            x,y = panel.data["x"],panel.data["y"]
            rate = x.new_tensor(test.rate.to_numpy())
            audit(aux,x[:2],rate[:2],fixed.anchor[:2],y[:2])
            legal = signal(aux,x,rate,fixed.anchor,y)
            outputs(panel,test,fold,fixed.anchor,legal,calibration,rows,statistics)
        print(f"Fold {fold}: same targets, three prefix supplies and frozen scales.",flush=True)
    physical = with_columns(pd.DataFrame(rows))
    anchor_parity(physical,old,BASE,BASE)
    compare = [(f"{mode}_auxiliary",ref) for mode in MODES for ref in (BASE,f"{mode}_persist")]
    compare.extend((f"{mode}_adapted",f"{mode}_auxiliary") for mode in MODES)
    compare.extend((f"{mode}_auxiliary","issued_auxiliary") for mode in MODES[1:])
    scores = fit_scores(physical,compare,(1,))
    physical.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(scales,ignore_index=True).to_csv(OUT/"source_scales.csv",index=False)
    pd.concat(statistics,ignore_index=True).to_csv(OUT/"orthogonal_alignment.csv.gz",index=False,compression=GZIP)
    scores.to_csv(OUT/"paired.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(definition),future_target_mask_verified=True,
                 fitted_on_issued_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print(scores.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
