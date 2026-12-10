"""Check physical short-hindcast time alignment under equal-rank projections."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analyze_alignment import paired, render
from episode_data import Support
from fit_modal import weights
from history_basis import native_defaults
from issue_panel import load_panel
from kinematics_data import device, digest
from local_data import load_pool
from modal_model import center, coordinates, spaces
from physical_metrics import rows as physical_rows
from readout_data import FIT, VALID
from score_calibrator import METRICS
from score_directions import IDS
from score_modal import references
from space_time import restore


HERE = Path(__file__).resolve().parent
OUT = HERE / "probe"
CUTS = (8, 12, 16)
ARMS = ("aligned", "mistimed", "motion", "history")
LABELS = dict(native="Native DiPred", fixed="Frozen combination", prior_final="Strong point",
              simple_refit="SimpleRes refit", aligned="Aligned hindcast", mistimed="Mistimed hindcast",
              motion="Observed motion", history="History space", strong_state_history="Strong history")
FEATURES = ("x", "h", "combo", "native")
KEYS = ["role", "domain", "file", "rate", "arm", "stratum"]


def short_issues(x, auxiliary):
    errors = []
    for cut in CUTS:
        prediction, _ = auxiliary.forecasts(x[:, :, :cut].contiguous())
        errors.append(x[:, :, cut:cut+4] - prediction)
    return torch.cat(errors, dim=2)


def gather_order(x):
    """Use fixed, case-specific nonzero shifts without inputs from held targets."""
    values = x[:, :, ::4, ::8, ::16].contiguous().cpu().numpy()
    offsets = np.stack([np.frombuffer(hashlib.sha256(v.tobytes()).digest(), np.uint8)[:3]
                        for v in values]).astype(np.int64) % 3 + 1
    order = (np.arange(4)[None, None, :] + offsets[:, :, None]) % 4
    order += np.arange(3)[None, :, None] * 4
    return torch.as_tensor(order.reshape(len(x), 12),device=x.device)


def recenter(x):
    return x - x.mean(dim=-2, keepdim=True)


def steps(x, first):
    return x - torch.cat((first, x[..., :-1, :]), dim=-2)


def normalize(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def lookup(query, key):
    return normalize(query) @ normalize(key).transpose(-1, -2)


def local_design(x, h, c, q, error, basis, order):
    basis = basis.double()
    x,h,c,q,error = (v.double() for v in (x,h,c,q,error))
    origin = x[:, :, -1:]
    x,h,c,q = (coordinates(v-origin,basis) for v in (x,h,c,q))
    error = coordinates(error,basis)
    last = x[..., -1:, :]
    pos = x[..., 8:, :] - x[..., [7, 11, 15], :].repeat_interleave(4, dim=-2)
    vel = x[..., 8:, :] - x[..., 7:-1, :]
    from_state = lookup(c-last, pos)
    from_step = lookup(steps(c,last), vel)
    mixed = (1.4 * from_step + .7 * from_state).softmax(dim=-1)
    clock = (2.1 * from_step).softmax(dim=-1)

    t = torch.linspace(.05,1,20,device=c.device)[None,None,None,:,None,None]
    curve = (2*t - 1).squeeze(-1)
    bend = (6*t.square() - 6*t + 1).squeeze(-1)
    motion = (last - x[..., 15:16, :])
    standard = [c, h-c, q-c, steps(c,last), steps(q,last), curve*motion, bend*motion]
    rms = vel.square().mean(dim=(-2, -1),keepdim=True).sqrt().clamp_min(1e-5)
    ratio = (q-h).square().mean(dim=(-2, -1),keepdim=True).sqrt() / rms
    activity = ratio.log1p().clamp(max=4).unsqueeze(-1)

    def pack(support):
        early = support[..., :4, :].mean(dim=-2, keepdim=True)
        late = support[..., 8:, :].mean(dim=-2, keepdim=True)
        residual = recenter(support)
        signals = [*standard, mixed@residual, clock@residual,
                   curve*(late-early), bend*support.mean(dim=-2,keepdim=True)]
        f = torch.stack([recenter(v) for v in signals], dim=-1)
        return torch.cat((f, f*(2*t-1), f*(6*t.square()-6*t+1), f*activity),dim=-1).float()

    if order is None:
        return pack(error)
    permutation = order[:,None,None,:,None].expand_as(error)
    shuffled = error.gather(-2, permutation)
    arms = dict(aligned=pack(error), mistimed=pack(shuffled), motion=pack(vel))
    return arms


def weighting(index, variance, mass):
    windows = index.groupby(["domain","file"]).file.transform("size").to_numpy()
    files = index.groupby("domain").file.nunique().reindex(index.domain).to_numpy()
    unit = np.asarray([variance[key] for key in index.domain])
    return mass / (unit*index.domain.nunique()*windows*files)


def select(split):
    table, cache, receipt = load_panel()
    i = np.flatnonzero(table.phase.eq(split))
    names = dict(x="x",h="strong_state_history",combo="ordinary_logit",native="native",y="y")
    return {k:cache[v][i] for k,v in names.items()}, table.iloc[i].reset_index(drop=True), receipt


def slices(n, batch=12):
    return (slice(j,min(j+batch,n)) for j in range(0,n,batch))


def design(pool, part, helper, anchor):
    x,h,c,q = (pool[k][part] for k in FEATURES)
    support = short_issues(x,helper)
    spaces_ = spaces(x,h,q)
    if anchor == "strong_history":
        h,c = c,h
    order = gather_order(x)
    fields = local_design(x,h,c,q,support,spaces_["native"],order)
    fields["history"] = local_design(x,h,c,q,support,spaces_["history"],None)
    return fields, spaces_, c, x, h, q, support, order


def apply_readout(fields, basis, readout):
    prediction = fields @ readout
    return center(restore(prediction.double() @ basis.double()))


def branch_basis(basis, arm):
    return basis["history" if arm == "history" else "native"]


@torch.inference_mode()
def fit(training, indexes, helper, anchor):
    gram = {}
    policy = weights(training[0],indexes[0])
    for pool,index,mass in zip(training,indexes,(.6,.4)):
        w = weighting(index,policy,mass)
        for s in slices(len(index)):
            fields,basis,c,*_ = design(pool,s,helper,anchor)
            error = pool["y"][s]-c
            for arm in ARMS:
                p = recenter(coordinates(error,branch_basis(basis,arm))).flatten(1).double()
                f = fields[arm].flatten(1,-2).double()
                a = f.transpose(1,2)
                v = a.new_tensor(w[s])[:,None,None]
                xx = ((a@f)*v).sum(0)
                xy = ((a@p.unsqueeze(-1))*v).sum(0)
                before = gram.get(arm,(0,0))
                gram[arm] = (before[0]+xx,before[1]+xy)
        print("Processed real fit windows",len(index),flush=True)
    coefs = {}
    for arm,(a,b) in gram.items():
        reg = .02*a.diag().clamp_min(1e-9).diag()
        coefs[arm] = torch.linalg.solve(a+reg,b).flatten().float()
        assert coefs[arm].isfinite().all()
    return coefs,policy


def audit(x,h,c,q,support,order,basis,readout,fields,helper):
    """Check that time controls preserve energies and the actual readout ignores basis coordinates."""
    torch.manual_seed(991)
    basis = basis["native"].double()
    ortho, _ = torch.linalg.qr(torch.randn((*basis.shape[:-1],basis.shape[-2]),device=x.device,dtype=basis.dtype))
    rotated = ortho @ basis
    alternatives = local_design(x,h,c,q,support,rotated,order)
    maximum = 0.
    for a in ("aligned","mistimed","motion"):
        d = apply_readout(fields[a],basis,readout[a])
        other = apply_readout(alternatives[a],rotated,readout[a])
        error = (d-other).abs().max().item()
        assert error < 2e-6, (a,error)
        maximum = max(maximum,error)
    proj = coordinates(support.double(),basis)
    moved = proj.gather(-2,order[:,None,None,:,None].expand_as(proj))
    assert torch.equal(proj.abs().sort(dim=-2).values,moved.abs().sort(dim=-2).values)
    assert torch.allclose(proj.unflatten(-2,(3,4)).square().sum((-1,-2)),
                          moved.unflatten(-2,(3,4)).square().sum((-1,-2)),rtol=1e-5,atol=1e-9)
    interrupted = x.clone()
    interrupted[:, :, 12:] += .002
    u = short_issues(interrupted,helper)
    assert torch.equal(support[:,:,:4],u[:,:,:4])
    assert not torch.equal(support[:,:,4:8],u[:,:,4:8])
    assert (order.reshape(-1,3,4) != torch.arange(12,device=x.device).view(1,3,4)).all()
    return maximum


@torch.inference_mode()
def evaluate(index,pool,readout,helper,anchor):
    output, energy = [], []
    rotation_drift = 0.
    for s in slices(len(index)):
        fields,basis,c,x,h,q,support,order = design(pool,s,helper,anchor)
        y = pool["y"][s]
        tags = index.iloc[s].to_dict("records")
        output.extend(physical_rows(tags,"fixed",c,y,c))
        if s.start == 0:
            rotation_drift = audit(x,h,c,q,support,order,basis,readout,fields,helper)
        for arm in ARMS:
            d = apply_readout(fields[arm],branch_basis(basis,arm),readout[arm])
            assert d.isfinite().all() and d.mean(2).abs().max()<2e-6
            output.extend(physical_rows(tags,arm,c+d,y,c))
            truth = center(y-c)
            dot = (d*truth).flatten(1).mean(1)
            en = d.square().flatten(1).mean(1)
            held_best = dot.clamp_min(0).square()/en.clamp_min(1e-20)
            e = truth.square().flatten(1).mean(1)
            energy.extend(dict(t,arm=arm,energy=a,dot=b,target_energy=r,aligned_scale_bound=z)
                          for t,(a,b,r,z) in zip(tags,torch.stack((en,dot,e,held_best),dim=-1).tolist()))
    raw = pd.DataFrame(output)
    assert len(raw)==len(index)*5*20
    return raw, pd.DataFrame(energy), rotation_drift


def report(raw,path,panel,anchor,arms=ARMS,labels=LABELS):
    data = references(raw,panel)
    data = data[data.anchor.eq(anchor)]
    values = [*METRICS[:5],"fluctuation","fluct_corr"]
    f = data.groupby(KEYS)[values].mean()
    for k,m in (("first",data.lead.eq(1)),("early5",data.lead.le(5)),("late5",data.lead.ge(16))):
        f[k] = data[m].groupby(KEYS).mse.mean()
    f = f.reset_index()
    f.to_csv(path/"files.csv.gz",index=False)
    f.groupby(["domain","stratum","arm","file"])[[*METRICS,"fluctuation","fluct_corr"]].mean().groupby(
        level=["domain","stratum","arm"]).mean().to_csv(path/"absolute.csv")
    result = []
    for (domain,stratum),block in f.groupby(["domain","stratum"]):
        for arm in arms:
            for ref in sorted(set(block.arm)-{arm}):
                for metric in METRICS:
                    risk = paired(block[block.arm.isin((arm,ref))],metric,"arm",arm,ref)
                    if risk:
                        result.append(dict(domain=domain,stratum=stratum,arm=arm,reference=ref,metric=metric,**risk))
    pd.DataFrame(result).to_csv(path/"paired.csv",index=False)
    curve = data.groupby([*KEYS,"lead"]).mse.mean().groupby(
        level=["domain","rate","arm","stratum","lead"]).mean().reset_index()
    curve.to_csv(path/"curves.csv",index=False)
    candidates = dict(labels)
    if anchor == "strong_history":
        candidates["fixed"] = "Frozen strong history"
        candidates.pop("strong_state_history",None)
    for (domain,rate,stratum), part in curve.groupby(["domain","rate","stratum"]):
        if domain in ("rayleigh_benard","source","numerical_cylinder"):
            t = part[part.arm.isin(candidates)].pivot(index="lead", columns="arm",values="mse")
            assert len(t)==20 and t.notna().all().all()
            required = {*arms,"fixed","native","simple_refit"}
            assert required <= set(t.columns)
            labels = {k:v for k,v in candidates.items() if k in t.columns}
            render(t,labels,path/f"{domain}_{stratum}_r{rate}")


def main(output,anchor):
    device()
    native_defaults()
    helper = Support()
    old, train, source = load_pool(FIT)
    activity, activity_index, prior = select("fit")
    assert len(train)==2199 and len(activity_index)==90
    fit_files = set(zip(train.domain,train.file)) | set(zip(activity_index.domain,activity_index.file))
    coefs, policy = fit((old,activity),(train,activity_index),helper,anchor)
    del old, activity
    output.mkdir(parents=True,exist_ok=True)
    detail = dict(code=digest(Path(__file__)),source_training=source,activity_issue=prior["cache_sha"],
                  fit_windows=[2199,90],coefs={k:v.tolist() for k,v in coefs.items()},
                  domain_loss_variance=policy,native_calls=0,confirmation_opened=0,
                  fit_window_mass=[.6,.4],penalty=.02,panels={},double_precision_projection=True,anchor=anchor)
    (output/"fit_only.json").write_text(json.dumps(detail,indent=2)+"\n")
    for panel in ("activity","canonical"):
        if panel == "activity":
            pool,index,r = select("development")
            identity = r["cache_sha"]
        else:
            pool,index,identity = load_pool(VALID)
            index["stratum"] = "canonical"
        assert len(index)==(42 if panel=="activity" else 372)
        assert fit_files.isdisjoint(zip(index.domain,index.file))
        raw,diagnostic,drift = evaluate(index,pool,coefs,helper,anchor)
        folder = output/panel
        folder.mkdir(exist_ok=True)
        raw.assign(anchor=anchor).to_csv(folder/"physical_leads.csv.gz",index=False)
        diagnostic.to_csv(folder/"alignment.csv.gz",index=False)
        report(raw.assign(anchor=anchor),folder,panel,anchor)
        detail["panels"][panel] = dict(identity=identity,posts=len(index),records=len(raw),
                                        rotation_max_abs_drift=drift)
        print("Scored all twenty leads",panel,len(index),flush=True)
    (output/"receipt.json").write_text(json.dumps(detail,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUT)
    parser.add_argument("--anchor",choices=("ordinary","strong_history"),default="ordinary")
    args = parser.parse_args()
    main(args.output,args.anchor)
