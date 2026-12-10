"""Compare direct signed lag-four supervision with differencing a matched direct corrector."""

from link_bridge import DIRECT, DIRECT_ARM, load_net

from time import perf_counter

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file, write
from boundary_edges import Fold
from episode_model import UNIT
from fit_age_probe import source_observation
from fit_driven import BASE, OUT as DRIVEN
from fit_edges import losses
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_prefix_adaptation import PrefixCorrection, inputs
from hidden_cache import RECORD
from joint_data import ROOT, Windows
from physical_fields import KEYS
from physical_scores import fit_scores
from ridge_data import FOLDS
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

LAG = 4
STEPS = (120,240)
OUT = ROOT/"signed_donor"


def difference(field):
    return field[:,:,LAG:]-field[:,:,:-LAG]


def recover(initial,shift):
    corrections = list(initial.unbind(2))
    for slot,v in enumerate(shift.unbind(2)):
        corrections.append(corrections[slot]+v)
    return torch.stack(corrections,dim=2)


def readout(net,features):
    n,t,_,h,w = features.shape
    a = features.flatten(0,1)
    local = net.features(a)
    delta = UNIT*net.head(local).reshape(n,t,2,h,w).transpose(1,2)
    return delta.repeat_interleave(4,-2).repeat_interleave(4,-1),local


@torch.inference_mode()
def propose(net,features):
    return torch.cat([readout(net,p)[0] for p in features.split(16)])


def train(folder,features,residual,draws,fold,stamp):
    if (folder/"receipt.json").exists():
        assert verify(folder)["definition"]==stamp
        return
    folder.mkdir(parents=True,exist_ok=True)
    torch.manual_seed(42)
    net = PrefixCorrection().cuda()
    op = torch.optim.AdamW(net.parameters(),lr=.00065,weight_decay=.001)
    trace = []
    start = perf_counter()
    target = difference(residual)
    for step,draw in enumerate(draws,1):
        ix = torch.as_tensor(draw,device=features.device)
        prediction,state = readout(net,features[ix,LAG:])
        own = target[ix]
        full,first,five,last = losses(prediction,own)
        op.zero_grad(set_to_none=True)
        (full/UNIT**2).backward()
        gradient = torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        head = net.head.weight.grad.norm()
        hidden = net.features[0].weight.grad.norm()
        if step==1:
            assert torch.count_nonzero(prediction)==0 and head>0
        if step==2:
            assert hidden>0
        op.step()
        measures = (full,first,five,last,prediction.square().mean(),state.var(unbiased=False),gradient,head,hidden)
        trace.append([step,perf_counter()-start,*torch.stack(measures).detach().cpu().tolist()])
        if step in STEPS:
            torch.save(net.state_dict(),folder/f"step{step}.pt")
    cols = ("step","seconds","lag4_mse","first_target","first5_targets","last5_targets",
            "action_power","state_variance","gradient","head_grad","hidden_grad")
    q = pd.DataFrame(trace,columns=cols)
    assert np.isfinite(q.to_numpy()).all()
    q.to_csv(folder/"train.csv",index=False)
    save_receipt(folder,"receipt.json",definition=stamp,fold=fold,seed=42,updates=len(draws),
                 count=sum(map(len,draws)),parameters=sum(p.numel() for p in net.parameters()),
                 new_native_denoises=0)


def record_change(rows,context,arm,step,target,estimate):
    dims = (1,3,4)
    u = (estimate*target).mean(dims)
    p,q = (v.square().mean(dims) for v in (estimate,target))
    values = dict(mse=(target-estimate).square().mean(dims),base=q,alignment=2*u,energy=p,
                  cosine=u/(p*q).sqrt().clamp_min(1e-18))
    cols = context[KEYS].reset_index(drop=True).assign(arm=arm,checkpoint=step,medium=context.medium.to_numpy())
    cpu = {k:t.cpu().numpy() for k,t in values.items()}
    rows.extend(cols.assign(lead=lead+LAG+1,**{k:v[:,lead] for k,v in cpu.items()}) for lead in range(20-LAG))


def aggregate(table):
    keys = ["medium","arm","checkpoint","group","file","rate"]
    data = table.groupby(keys)[["mse","base","alignment","energy","cosine"]].mean().reset_index()
    rows = []
    rng = np.random.default_rng(9077)
    for (medium,step),q in data.groupby(["medium","checkpoint"]):
        raw = q.pivot(index=["group","file"],columns=["arm","rate"],values="mse")
        assert raw.notna().all().all()
        grouped = raw.groupby(level="group").sum()
        angle = q.groupby(["arm","rate"]).cosine.mean().groupby(level=0).mean()
        base = grouped["zero"].to_numpy()
        indices = rng.integers(0,len(base),size=(4000,len(base)))
        for arm in ("point_difference","signed_change"):
            v = grouped[arm].to_numpy()
            refs = ("zero","point_difference") if arm=="signed_change" else ("zero",)
            for ref in refs:
                b = grouped[ref].to_numpy()
                draw = 100*(1-v[indices].sum(1)/b[indices].sum(1)).mean(1)
                lo,hi = np.quantile(draw,[.025,.975])
                rows.append(dict(medium=medium,checkpoint=step,arm=arm,reference=ref,
                                 gain_pct=100*(1-v.sum(0)/b.sum(0)).mean(),group_lo=lo,group_hi=hi,
                                 cosine=angle[arm],originals=len(raw),groups=len(base)))
    return pd.DataFrame(rows)


def run():
    OUT.mkdir(exist_ok=True)
    bank = Windows()
    earlier = checked(DRIVEN/"42_240","physical_leads.csv.gz")
    stamp = OUT/"definition.json"
    write(stamp,dict(code={name:sha_file(ROOT/name) for name in ("SIGNED_DONOR_PROTOCOL.md","signed_donor.py")},
                     data=bank.bank.provenance,frozen=bank.hashes,issue=sha_file(RECORD/"receipt.json"),
                     control=sha_file(DIRECT/"42"/"receipt.json"),lag=LAG,training_starts_at=5))
    points,changes,fits,source_traces = [],[],{},[]
    order = checked(DIRECT/"42","draws.csv.gz")
    for fold in range(len(FOLDS)):
        source,held,draws = bank.fold(fold)
        original = order[order.fold.eq(fold)].sort_values(["level_0","level_1"]).slot.to_numpy()
        np.testing.assert_array_equal(original,np.asarray(draws[:STEPS[-1]]).flatten())
        local = Fold(fold,bank.bank.fold(fold))
        x = source_observation(local,bank.roster[bank.roster.fold.eq(fold)],source.rows)
        anchor = source.prior.anchor
        train_input = inputs(x,anchor,x.new_tensor(source.rows.rate.to_numpy()))[DIRECT_ARM]
        folder = OUT/str(fold)
        train(folder,train_input,source.truth-anchor,draws[:STEPS[-1]],fold,sha_file(stamp))
        fits[str(fold)] = sha_file(folder/"receipt.json")
        plain = load_net(DIRECT/"42",fold,DIRECT_ARM,PrefixCorrection())
        previous_dir = DIRECT/"42"/str(fold)/DIRECT_ARM
        new = PrefixCorrection().cuda().eval()
        for item in held:
            records(points,item.panel,fold,BASE,0,42,item.prior.anchor.cpu())
        for step in STEPS:
            new_file,old_file = [p/f"step{step}.pt" for p in (folder,previous_dir)]
            for net,path in ((new,new_file),(plain,old_file)):
                assert sha_file(path)==verify(path.parent)["products"][path.name]
                net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True))
            u = propose(plain,train_input)
            v = propose(new,train_input[:,LAG:])
            change = difference(source.truth-anchor)
            record_change(source_traces,source.rows,"point_difference",step,change,difference(u))
            record_change(source_traces,source.rows,"signed_change",step,change,v)
            for item in held:
                q,x = item.prior.anchor,item.panel.data["x"]
                f = inputs(x,q,x.new_tensor(item.rows.rate.to_numpy()))[DIRECT_ARM]
                u,v = propose(plain,f),propose(new,f[:,LAG:])
                seed = u[:,:,:LAG]
                checked_point = recover(seed.double(),difference(u.double())).to(u)
                torch.testing.assert_close(checked_point,u,atol=0,rtol=0)
                records(points,item.panel,fold,"point_difference",step,42,(q+checked_point).cpu())
                records(points,item.panel,fold,"signed_change",step,42,(q+recover(seed,v)).cpu())
                change = difference(item.truth-q)
                for arm,guess in (("zero",torch.zeros_like(v)),("point_difference",difference(u)),("signed_change",v)):
                    record_change(changes,item.rows,arm,step,change,guess)
        print(f"Fold {fold}: real four-frame donor supervision and reconstruction at both budgets.",flush=True)
    physical = with_columns(pd.DataFrame(points))
    anchor_parity(physical,earlier,BASE,BASE)
    raw = pd.concat(changes,ignore_index=True)
    raw.to_csv(OUT/"change_leads.csv.gz",index=False,compression=GZIP)
    pd.concat(source_traces,ignore_index=True).to_csv(OUT/"source_change_leads.csv.gz",index=False,compression=GZIP)
    physical.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    score = aggregate(raw)
    score.to_csv(OUT/"change_paired.csv",index=False)
    point = fit_scores(physical,[("point_difference",BASE),("signed_change",BASE),
                                 ("signed_change","point_difference")],STEPS)
    point.to_csv(OUT/"point_paired.csv",index=False)
    save_receipt(OUT,"receipt.json",definition=sha_file(stamp),fits=fits,direct_reconstruction_verified=True,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(score.round(5).to_string(index=False))
    print(point.query('view=="full" and metric=="mse" and rate==0')[
        ["scope","checkpoint","arm","reference","effect_pct","group_lo","group_hi"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
