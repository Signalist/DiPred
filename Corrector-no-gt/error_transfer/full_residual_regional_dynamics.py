"""Fit signed, horizon-specific regional dynamics from measured velocities and evaluate on fixed source histories."""
from collections import Counter

import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import linearized, wave
from .full_residual_spatial_response import cosine_basis
from .full_residual_strip_history import Bank, StripGrid, split
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


GAPS = (0, 10, 30, 70)
VIEWS = ("local20", "joint20", "joint100", "flow20")
NAMES = ("em", "pp", "aa", "bb", "ab", "ae", "be")
# Inner products of target E, baseline direction A and added direction B.


class Design:
    def __init__(self, bank, train):
        volumes = []
        geometry = []
        for i in train:
            z = bank.values[i, :bank.lengths[i]].double()
            dif = z[1:] - z[:-1]
            grams = torch.einsum("trc,trd->rcd", dif, dif)
            volumes.append(grams / grams.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None].clamp_min(1e-16))
            geometry.append(self.mean_features(z.mean(0)[None])[0])
        _, spatial = torch.linalg.eigh(torch.stack(volumes).mean(0))
        self.project = spatial[:, :, -10:]
        conditions = torch.stack(geometry)
        self.center = conditions.mean(0)
        _, _, components = torch.linalg.svd(conditions-self.center, full_matrices=False)
        self.condition_axes = components[:3].T
        self.condition_scale = ((conditions-self.center) @ self.condition_axes).std(0).clamp_min(1e-6)
        self.clock = cosine_basis(20, "cuda")

    @staticmethod
    def mean_features(value):
        mean = value.flatten(1)
        scale = mean.square().mean(1, keepdim=True).clamp_min(1e-12).sqrt()
        return torch.cat((mean/scale/mean.shape[1]**.5, scale.log()), 1)

    def inputs(self, x):
        last = x[:, -20:]
        # A single causal physical unit is common across the joint input views and output.
        scale = (last-last.mean(1, keepdim=True)).square().mean((1, 2, 3)).clamp_min(1e-8).sqrt()
        z = torch.einsum("btrc,rcd->btrd", x, self.project)
        chunks = z.unflatten(1, (5, 20))
        means = chunks.mean(2)
        waves = (chunks-means[:, :, None])/scale[:, None, None, None, None]
        recent = torch.einsum("kt,btrd->brkd", self.clock[1:7], waves[:, -1])
        early = torch.einsum("kt,bntrd->brnkd", self.clock[1:3], waves[:, :-1]).flatten(2, 3)
        offsets = (means[:, :-1]-means[:, -1:]).transpose(1, 2)/scale[:, None, None, None]
        cond = ((self.mean_features(last.mean(1))-self.center) @ self.condition_axes/self.condition_scale).clamp(-3, 3)
        joint = recent.flatten(1)
        return dict(local20=recent.flatten(2), joint20=joint,
                    joint100=torch.cat((joint, early.flatten(1), offsets.flatten(1)), 1),
                    flow20=torch.cat((joint, (joint[:, :, None]*cond[:, None]).flatten(1)), 1)), scale


def samples(bank, design, i, lo, hi, stride):
    starts = torch.arange(lo+80, hi-(20+max(GAPS)+10)+1, stride, device="cuda")
    times = starts[:, None]+torch.arange(-80, 20, device="cuda")
    x, scale = design.inputs(bank.values[i, times].double())
    times = starts[:, None, None]+20+torch.tensor(GAPS, device="cuda")[None, :, None]+torch.arange(10, device="cuda")
    y = bank.values[i, times].double()
    y = (y-y.mean(2, keepdim=True))/scale[:, None, None, None, None]
    return x, y


def fit(bank, design, sections, views):
    counts = Counter(bank.rows[i]["re"] for i, _, _ in sections)
    moments = {}
    for i, lo, hi in sections:
        x, y = samples(bank, design, i, lo, hi, 2)
        for view in views:
            for region in (range(3) if view=="local20" else [None]):
                a = x[view] if region is None else x[view][:, region]
                b = y if region is None else y[:, :, :, region]
                b = b.flatten(1)
                weight = 1/(len(a)*counts[bank.rows[i]["re"]])
                xx, xy = weight*(a.T@a), weight*(a.T@b)
                key = view, region
                if key not in moments:
                    moments[key] = xx, xy
                else:
                    moments[key][0].add_(xx)
                    moments[key][1].add_(xy)
    weights = {}
    for k, (xx, xy) in moments.items():
        diag = xx.diagonal()
        # Frozen penalty for both shared and per-record fits. A floor regularizes rare geometry projections.
        penalty = .15*(diag + .02*diag.mean()).clamp_min(1e-12)
        weights[k] = torch.linalg.solve(xx + penalty.diag(), xy)
    return weights


def predict(weights, x, scale, view):
    if view == "local20":
        out = torch.stack([(x[view][:, region]@weights[view, region]).reshape(len(scale), len(GAPS), 10, -1)
                           for region in range(3)], 3)
    else:
        out = (x[view]@weights[view, None]).reshape(len(scale), len(GAPS), 10, 3, -1)
    return out*scale[:, None, None, None, None]


def inner(x,y):
    return (x.flatten(1)*y.flatten(1)).mean(1)


def moments(e, p, a, b):
    return torch.stack((inner(e,e), inner(p,p), inner(a,a), inner(b,b), inner(a,b), inner(a,e), inner(b,e)),1)


def fit_responses(data, train, grid, model, draw, sampler):
    """Fit both physical readouts solely on the seven training Re before calibrating on any of the other three."""
    files = {data.rows[i]["file"] for i in train}
    weights = {}
    for seed in (42, 7):
        cases = [c for c in data.cases(200,"fit",seed) if c["file"] in files]
        counts = Counter(c["re"] for c in cases)
        grams = {}
        for batch in groups(cases,4):
            assert len({c["file"] for c in batch})==1
            seq = data.load(batch,100)
            snaps = []
            def capture(t,h,p):
                snaps.append((h,draw.field,p))
            predict_without_source_donors(model,seq[:,:,:20].contiguous(),5,batch,capture)
            for j in (1,4):
                h,native,p = snaps[j]
                actual = seq[:,:,20*j+10:20*j+20]
                delta = grid.decode(grid.encode(wave(actual-h[:,:,10:])))
                primal,response = linearized(sampler.draw,h,torch.cat((torch.zeros_like(delta),delta),2))
                torch.testing.assert_close(primal,native,atol=5e-6,rtol=0)
                target = seq[:,:,20*j+20:20*j+40]-p
                z = torch.cat([wave(v).flatten(1,2) for v in (p,native,response,target)],1).flatten(2).double()
                gram = (z@z.transpose(1,2)).sum(0)/(z.size(2)*counts[batch[0]["re"]])
                if j in grams:
                    grams[j].add_(gram)
                else:
                    grams[j] = gram
        for j,gram in grams.items():
            xx,xy = gram[:120,:120],gram[:120,120:]
            diag = xx.diagonal()
            reg = .03*torch.maximum(diag,diag.mean()*.001)+1e-16
            weights[seed,20*j] = torch.linalg.solve(xx+reg.diag(),xy).T.contiguous()
    return weights


def collect(bank, design, shared, data, train, held, grid):
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    sampler = SingleDiffusion(draw.native)
    w = fit_responses(data, train, grid, model, draw, sampler)
    torch.save({k:v.cpu() for k,v in w.items()},ROOT/"weights/full_residual_regional_response.pt")
    rows = []
    for i in held:
        info = data.rows[i]
        n = bank.lengths[i]
        mid = n//2
        for half, (lo, hi, other_lo, other_hi) in enumerate(((0,mid,mid,n),(mid,n,0,mid))):
            assert hi<=other_lo or other_hi<=lo
            law = fit(bank, design, [(i,other_lo,other_hi)], ["joint20","joint100"])
            origins = np.linspace(lo+80,hi-120,8).astype(int)
            assert len(set(origins))==8 and origins[-1]+120<=hi
            starts = torch.tensor(origins,device="cuda")
            pre = bank.values[i, starts[:,None]+torch.arange(-80,20,device="cuda")].double()
            inputs, scale = design.inputs(pre)
            forecasts = {name:predict(shared,inputs,scale,name) for name in VIEWS}
            for view in ("joint20","joint100"):
                forecasts["same_record_"+view] = predict(law,inputs,scale,view)
            forecasts["other_start"] = forecasts["joint20"].roll(1,0)
            batch = [dict(info,start=int(t)) for t in origins]
            seq = data.load(batch,100)
            initial = seq[:,:,:20].contiguous()
            snapshots = []
            def capture(t,h,p):
                assert torch.equal(h, snapshots[-1][2] if snapshots else initial)
                snapshots.append((h,draw.field,p))
            predict_without_source_donors(model,initial,5,batch,capture)
            for gi,gap in enumerate(GAPS):
                actual = wave(seq[:,:,20+gap:30+gap])
                target = grid.encode(actual).double()
                t = (gap+10)//20
                # Native JVP readouts are available for windows 2 and 5.
                propagate = gap in (10,70)
                if propagate:
                    h,native,p = snapshots[t]
                    issued = grid.encode(wave(h[:,:,10:])).double()
                    err = (seq[:,:,20*(t+1):20*(t+2)]-p).double()
                    context = torch.cat((wave(p).flatten(1,2),wave(native).flatten(1,2)),1).flatten(2).double()
                    def response(coeffs):
                        part = grid.decode(coeffs.float())
                        primal,tangent=linearized(sampler.draw,h,torch.cat((torch.zeros_like(part),part),2))
                        torch.testing.assert_close(primal,native,atol=5e-6,rtol=0)
                        return wave(tangent).flatten(1,2).flatten(2).double()
                    issue_response=response(issued)
                for arm in [*forecasts, "measured"]:
                    pred=target if arm=="measured" else forecasts[arm][:,gi]
                    def add(level,seed,value,region="all"):
                        for origin,m in zip(origins,value.tolist()):
                            rows.append(dict(file=info["file"],condition=info["re"],half=half,origin=origin,gap=gap,
                                             arm=arm,level=level,readout=seed,region=region,**dict(zip(NAMES,m))))
                    for reg,sl in (("all",slice(None)),("interior",slice(1,2))):
                        y=target[:,:,sl]
                        base=issued[:,:,sl] if propagate else torch.zeros_like(y)
                        add("parent",0,moments(y,y,base,pred[:,:,sl]),reg)
                    if not propagate:
                        continue
                    drive=response(pred)
                    for seed in (42,7):
                        readout=w[seed,20*t]
                        current=(readout[:,:80]@context).reshape_as(err)
                        a=(readout[:,80:]@issue_response).reshape_as(err)
                        b=(readout[:,80:]@drive).reshape_as(err)
                        add("child",seed,moments(err-current,err,a,b))
        print("evaluated",info["file"],flush=True)
    return pd.DataFrame(rows)


def summarize(d):
    keys=["gap","arm","level","readout","region"]
    raw=d.groupby(keys+["condition","file"])[list(NAMES)].mean().groupby(keys+["condition"]).mean()
    rows=[]
    for key,g in raw.reset_index().groupby(keys):
        for _,rr in g.iterrows():
            training=g[g.condition!=rr.condition][list(NAMES)].mean()
            xx=np.array([[training.aa,training.ab],[training.ab,training.bb]])
            w=np.linalg.solve(xx+np.diag(.02*np.maximum(xx.diagonal(),1e-20)),
                              [training.ae,training.be]) if training.aa>1e-20 else np.array([0,training.be/max(1.02*training.bb,1e-20)])
            v=training.ae/max(1.02*training.aa,1e-20)
            base=rr.em-2*v*rr.ae+v*v*rr.aa
            improved=rr.em-2*(w[0]*rr.ae+w[1]*rr.be)+w[0]**2*rr.aa+2*w[0]*w[1]*rr.ab+w[1]**2*rr.bb
            direct=rr.em-2*rr.be+rr.bb
            rows.append(dict(zip(keys,key),condition=rr.condition,base=base,combined=improved,direct=direct,power=rr.pp,
                             a=v,combined_a=w[0],combined_b=w[1]))
    re=pd.DataFrame(rows)
    eq=re.groupby(keys)[["base","combined","direct","power"]].mean().reset_index().assign(condition="equal_Re")
    s=pd.concat((re,eq),ignore_index=True)
    s["increment_pp"]=100*(s.base-s.combined)/s.power
    s["combined_gain_pct"]=100*(1-s.combined/s.power)
    s["raw_forecast_skill_pct"]=np.where(s.level=="parent",100*(1-s.direct/s.power),np.nan)
    return s


@torch.inference_mode()
def main():
    data=Episodes("dipred","fit")
    grid=StripGrid().cuda()
    bank=Bank(data,grid)
    train,held=split(bank)
    design=Design(bank,train)
    shared=fit(bank,design,[(i,0,bank.lengths[i]) for i in train],VIEWS)
    torch.save(dict(weights={k:v.float().cpu() for k,v in shared.items()},gaps=GAPS,spatial=design.project.cpu(),
                    center=design.center.cpu(),condition_axes=design.condition_axes.cpu(),condition_scale=design.condition_scale.cpu(),
                    train=[data.rows[i]["file"] for i in train],held=[data.rows[i]["file"] for i in held]),
               ROOT/"weights/full_residual_regional_dynamics.pt")
    d=collect(bank,design,shared,data,train,held,grid)
    d.to_csv(ROOT/"results/full_residual_regional_dynamics_records.csv.gz",index=False)
    s=summarize(d)
    s.to_csv(ROOT/"results/full_residual_regional_dynamics_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and region=="all" and gap in [10,70] and readout!=7')[
        ["gap","arm","level","raw_forecast_skill_pct","increment_pp","combined_gain_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    configure("cuda")
    main()
