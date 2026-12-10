"""Compare source-fitted link transport under legal and retrospective signed donors."""

from joint_data import ROOT, TILE, Windows, dot, pair_index, tiles, unit

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from edge_state import expand
from episode_model import coarse
from fit_age_probe import source_observation
from fit_driven import BASE, OUT as DRIVEN
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pair_relations import OUT as PAIRS, Reader, domains, estimate, file_mean, match_table, prepare, tables
from fit_prefix_adaptation import OUT as DIRECT, PrefixCorrection, inputs, predict
from hidden_cache import RECORD
from joint_corrector import unfold_velocity
from physical_fields import KEYS
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/"donor_bridge"
DIRECT_ARM = "issued_context"
ARMS = ("legal_direct","legal_issued_motion","offline_true","legal_direct_table","offline_true_table")


def changes(field):
    coarse_field = coarse(field)
    return coarse_field-torch.cat((coarse_field[:,:,:1],coarse_field[:,:,:-1]),dim=2)


def load_net(out,fold,arm,model):
    folder = out/str(fold)/arm
    p = folder/"step240.pt"
    assert verify(out)["fits"][f"{fold}/{arm}"]==sha_file(folder/"receipt.json")
    assert verify(folder)["products"][p.name]==sha_file(p)
    model.load_state_dict(torch.load(p,map_location="cpu",weights_only=True))
    return model.cuda().eval()


def pack_actions(item,x,pairs,direct,rho_table,rms,pair_pack):
    legal = item.prior.anchor
    xrate = x.new_tensor(item.rows.rate.to_numpy())
    p = predict(direct,inputs(x,legal,xrate)[DIRECT_ARM],legal)
    v_leg = changes(p-legal)
    v_motion = changes(legal)
    remainder = item.truth-legal
    # Truth enters only the diagnostic donor and the eventual scores.
    v_true = changes(remainder)
    later,earlier,lag,_ = pair_index(legal.device)
    select = lag.eq(4)
    later,earlier = later[select],earlier[select]
    source_width = match_table(rms,item.rows)[:,select,...,1:2]
    relation = estimate(pairs,pair_pack,"aligned")[:,select,...,1:2]
    constant = match_table(rho_table,item.rows)[:,select,...,1:2]
    leg,mot,correct = [unit(tiles(a)[:,earlier]) for a in (v_leg,v_motion,v_true)]
    geometry = dict(legal_direct=leg,legal_issued_motion=mot,offline_true=correct,
                    legal_direct_table=leg,offline_true_table=correct)
    directions = {arm:state*source_width*(constant if arm.endswith("_table") else relation)
                  for arm,state in geometry.items()}
    donor_cosine = {k:dot(v,correct) for k,v in geometry.items()}
    return later,tiles(v_true)[:,later],remainder,directions,donor_cosine


def integrated(action,later,reference):
    patch = action.new_zeros(len(action),20,reference.shape[-2]//(4*TILE),reference.shape[-1]//(4*TILE),2*TILE**2)
    patch[:,later] = action
    return expand(unfold_velocity(patch.cumsum(dim=1)))


def calibrate(source,data):
    later,target,residual,actions,_ = data
    scales = {}
    for arm,v in actions.items():
        addition = integrated(v,later,residual)
        scores = {
            "increment_alignment": (2*target*v).mean((1,2,3,4)),
            "increment_power": v.square().mean((1,2,3,4)),
            "point_alignment": (2*residual*addition).mean((1,2,3,4)),
            "point_power": addition.square().mean((1,2,3,4)),
        }
        combos = torch.stack(tuple(scores.values()),dim=1)
        for key,idx in domains(source.rows):
            avg = file_mean(combos[idx],source.rows.iloc[idx])
            scale = (.5*avg[::2]/avg[1::2].clamp_min(1e-20)).clamp(-2,2)
            scales[(arm,*key)] = scale
    return scales


def calibrated(item,data,scales,fold,stats,diagnosis):
    later,target,residual,actions,cosine = data
    base = item.prior.anchor
    records(stats,item.panel,fold,BASE,0,42,base.cpu())
    keys = item.rows[KEYS].reset_index(drop=True).assign(medium=item.rows.medium.to_numpy(),scope=item.panel.scope)
    action_axes = (2,3,4)
    for arm,v in actions.items():
        gain = torch.stack([scales[(arm,m,r)] for m,r in zip(item.rows.medium,item.rows.rate)])
        q = v*gain[:,None,None,None,0:1]
        addition = integrated(v,later,residual)*gain[:,1,None,None,None,None]
        records(stats,item.panel,fold,arm,1,42,(base+addition).cpu())
        error = (target-q).square().mean(action_axes)
        baseline = target.square().mean(action_axes)
        inner = (2*target*q).mean(action_axes)
        power = q.square().mean(action_axes)
        axes = dict(mse=error,base_mse=baseline,alignment=inner,power=power,
                    donor_cosine=cosine[arm].mean((2,3)))
        for j,lead in enumerate(later.cpu().tolist()):
            diagnosis.append(keys.assign(arm=arm,lead=lead+1,**{n:t[:,j].cpu().numpy() for n,t in axes.items()}))


def interval_scores(raw):
    keys = ["medium","group","file","rate","arm"]
    rng = np.random.default_rng(6573)
    metric = ["mse","base_mse","donor_cosine","alignment","power"]
    data = raw.groupby(keys)[metric].mean().reset_index()
    out = []
    for (medium,arm),v in data.groupby(["medium","arm"]):
        cumulative = v.pivot(index=["group","file"],columns="rate",values=["mse","base_mse"])
        assert cumulative.notna().all().all()
        grouped = cumulative.groupby(level="group").sum()
        curr,base = (grouped[key].to_numpy() for key in ("mse","base_mse"))
        ix = rng.integers(0,len(curr),size=(4000,len(curr)))
        values = 100*(1-curr[ix].sum(1)/base[ix].sum(1)).mean(1)
        gain = 100*(1-curr.sum(0)/base.sum(0)).mean()
        lo,hi = np.quantile(values,[.025,.975])
        nums = v.groupby("rate")[metric].mean().mean()
        out.append(dict(medium=medium,arm=arm,gain_pct=gain,group_lo=lo,group_hi=hi,
                        files=len(cumulative),groups=len(curr),**nums.to_dict()))
    return pd.DataFrame(out)


@torch.inference_mode()
def run():
    OUT.mkdir(exist_ok=True)
    windows = Windows()
    known = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    definition = OUT/"definition.json"
    write(definition,dict(code={name:sha_file(ROOT/name) for name in ("BRIDGE_PROTOCOL.md","link_bridge.py")},
                          data=windows.bank.provenance,issue=sha_file(RECORD/"receipt.json"),
                          direct=sha_file(DIRECT/"42"/"receipt.json"),pair=sha_file(PAIRS/"receipt.json"),
                          frozen=windows.hashes,lag=4,offline_uses_true_donor=True))
    rows,diagnosis,calibration = [],[],[]
    for fold in range(len(FOLDS)):
        source,held,_ = windows.fold(fold)
        local = Fold(fold,windows.bank.fold(fold))
        x = source_observation(local,windows.roster[windows.roster.fold.eq(fold)],source.rows)
        src = prepare(source)
        relation = load_net(PAIRS,fold,"aligned",Reader(src.shared.shape[-1]+src.edge["aligned"].shape[-1]))
        direct = load_net(DIRECT/"42",fold,DIRECT_ARM,PrefixCorrection())
        rho,sigma = tables(src)
        train = pack_actions(source,x,relation,direct,rho,sigma,src)
        coefficients = calibrate(source,train)
        for (arm,medium,rate),v in coefficients.items():
            calibration.append(dict(fold=fold,arm=arm,medium=medium,rate=rate,increment=float(v[0]),point=float(v[1])))
        for item in held:
            candidate = pack_actions(item,item.panel.data["x"],relation,direct,rho,sigma,prepare(item))
            calibrated(item,candidate,coefficients,fold,rows,diagnosis)
        print(f"Fold {fold}: same legal lag 4 affinity, legal and retrospective signed donors.",flush=True)
    raw = with_columns(pd.DataFrame(rows))
    anchor_parity(raw,known,BASE,BASE)
    raw.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    increments = pd.concat(diagnosis,ignore_index=True)
    increments.to_csv(OUT/"increment_leads.csv.gz",index=False,compression=GZIP)
    inc = interval_scores(increments)
    inc.to_csv(OUT/"increment_paired.csv",index=False)
    point = fit_scores(raw,[(arm,BASE) for arm in ARMS],(1,))
    point.to_csv(OUT/"point_paired.csv",index=False)
    pd.DataFrame(calibration).to_csv(OUT/"source_scales.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(definition),past_truth_diagnostic_only=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(inc[["medium","arm","gain_pct","group_lo","group_hi","donor_cosine"]].round(5).to_string(index=False))
    print(point.query('view=="full" and rate==0 and metric=="mse"')[
        ["scope","arm","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
