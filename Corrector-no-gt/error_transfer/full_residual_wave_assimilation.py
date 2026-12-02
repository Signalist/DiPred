"""Estimate the signed coarse error from observed phase and current publications, then test its native response."""
import argparse
import json
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_learned_tangent import Bank
from .full_residual_learned_release import summarize
from .full_residual_native_tangent import linearized, wave
from .full_residual_wave_observer import WaveObserver, path as observer_path
from .metrics import record
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


OBSERVERS = ("ordered", "unordered", "issued")
COMPONENTS = ("direct", "tangent", "combined")


def weight_path(seed, observer):
    return ROOT/"weights"/f"full_residual_wave_assimilation_{observer}_{seed}.npz"


class Estimate:
    def __init__(self, seed, observer):
        self.observer = observer
        self.net = WaveObserver(observer != "unordered").cuda().eval()
        # The issued-only control uses just the deterministic spatial transform.
        if observer != "issued":
            ck = torch.load(observer_path(seed, observer == "ordered"), map_location="cuda")
            self.net.load_state_dict(ck["model"])
        self.grid = self.net.grid
        ky, kx = torch.where(self.grid.mask)
        longer = (ky.double()/64).square() + (kx.double()/128).square() <= (1/16)**2
        self.band = torch.cat((longer.long(), 2+longer.long()))
        self.weights = {}

    def initial(self, x):
        if self.observer == "issued":
            return None
        return self.net.initial(self.grid.encode(x))

    def design(self, state, earlier, issued, window_index, parent):
        n = len(issued)
        if parent:
            field = issued[:, :, 10:]
            gap = 20*window_index-10
            recent_gap = 10
        else:
            field = issued
            gap = 20*window_index
            recent_gap = 0
        known = self.grid.encode(wave(field))
        if self.observer == "issued":
            return known[..., None]
        clocks = torch.arange(1, field.size(2)+1, device=field.device).expand(n, -1)
        original = self.net.advance(state, clocks+gap)
        recent = self.net.advance(self.initial(earlier), clocks+recent_gap)
        return torch.stack((known, original, recent), -1)

    def predict(self, z, j, parent):
        w = self.weights["parent" if parent else "child"][min(j,3)-1]
        return (z*w[self.band]).sum(-1)

    def load(self, seed):
        with np.load(weight_path(seed, self.observer)) as archive:
            self.weights = {k:torch.tensor(archive[k], device="cuda", dtype=torch.float32)
                            for k in ("parent","child","scale")}


def per_band_moments(z, y, bands):
    joint = torch.cat((z, y[...,None]), -1).double()
    values = []
    for k in range(4):
        part = joint[:, :, bands==k].flatten(1,2)
        values.append((part.transpose(1,2)@part)/part.size(1))
    return torch.stack(values, 1).cpu().numpy()


def source_average(entries):
    # Four origins per file. Each file, then each Re, gets equal weight.
    per_re = {}
    for condition, files in entries.items():
        per_re[condition] = np.mean([np.mean(v, axis=0) for v in files.values()], axis=0)
    return np.mean(list(per_re.values()), axis=0)


def append_values(groups_by_regime, meta, values):
    for row, v in zip(meta.itertuples(), values):
        groups_by_regime.setdefault(row.condition, {}).setdefault(row.file, []).append(v)


def case_indices(bank, dataset):
    regimes = sorted(bank.meta.condition.unique())
    held = regimes[2::3]
    is_held = bank.meta.condition.isin(held)
    return bank.meta.index[is_held if dataset=="held" else ~is_held].to_numpy()


def known_state(bank, ids, j):
    same = torch.as_tensor(ids, device="cuda")
    return (bank.issued[same,0], bank.issued[same,j-1], bank.issued[same,j], bank.issued[same,j+1])


@torch.inference_mode()
def fit_fields(est, bank, ids):
    sums = {(which,stage):{} for which in ("parent","child") for stage in (1,2,3)}
    for batch in groups(ids,16):
        idx = torch.as_tensor(batch, device="cuda")
        state = est.initial(bank.issued[idx,0])
        for j in range(1,10):
            _, old, h, p = known_state(bank,batch,j)
            for which, prior, issued, truth in (("parent", old, h, bank.truth[idx,j]), ("child",h,p,bank.truth[idx,j+1])):
                parent = which=="parent"
                features = est.design(state, prior, issued, j, parent)
                truth = (truth-issued)[:, :, 10:] if parent else truth-issued
                target = est.grid.encode(wave(truth))
                values = per_band_moments(features, target, est.band)
                append_values(sums[which,min(j,3)], bank.meta.loc[batch], values)
    for which in ("parent","child"):
        weights = []
        for stage in (1,2,3):
            m = source_average(sums[which,stage])
            xx, xy = m[:,:-1,:-1], m[:,:-1,-1]
            diag = xx.diagonal(axis1=1,axis2=2)
            ridge = .04*np.maximum(diag, diag.mean(1,keepdims=True)*.005)
            reg = np.eye(xx.shape[1])[None]*(ridge[:,None]+1e-12)
            weights.append(np.linalg.solve(xx+reg, xy[...,None])[...,0])
        est.weights[which] = torch.tensor(np.stack(weights), device="cuda", dtype=torch.float32)


@torch.inference_mode()
def propagation_stats(est, sampler, bank, ids, role):
    out = []
    for batch in groups(ids, 4):
        ix = torch.as_tensor(batch, device="cuda")
        state = est.initial(bank.issued[ix,0])
        for j in range(1,10):
            _, old, h, p = known_state(bank,batch,j)
            q = est.predict(est.design(state, old, h, j, True), j, True)
            part = est.grid.decode(q)
            perturbation = torch.cat((torch.zeros_like(part), part), 2)
            primal, response = linearized(sampler.draw, h, perturbation)
            torch.testing.assert_close(primal, bank.raw[ix,j+1], rtol=0, atol=5e-6)
            tangent = wave(response)
            direct = est.grid.decode(est.predict(est.design(state,h,p,j,False),j,False))
            e = bank.truth[ix,j+1]-p
            actual_parent = est.grid.encode(wave((bank.truth[ix,j]-h)[:,:,10:]))
            dims = (2,3,4)
            def mean_product(a,b):
                return (a.double()*b.double()).mean(dims)
            fields = dict(mse=mean_product(e,e), tangent_dot=mean_product(e,tangent),
                          tangent_power=mean_product(tangent,tangent), direct_dot=mean_product(e,direct),
                          direct_power=mean_product(direct,direct), shared=mean_product(direct,tangent),
                          reversed_dot=mean_product(e,tangent.flip(2)))
            n = len(ix)
            a = actual_parent.reshape(n,10,2,-1).double()
            b = q.reshape_as(a).double()
            fields.update(parent_dot=(a*b).mean((1,3)), parent_power=a.square().mean((1,3)),
                          state_power=b.square().mean((1,3)))
            stats = torch.stack(list(fields.values()),-1).cpu().numpy()
            for row, v in zip(bank.meta.loc[batch].itertuples(), stats):
                for channel, numbers in enumerate(v):
                    out.append(dict(role=role, file=row.file, origin=row.origin, condition=row.condition,
                                    window=j+1, stage=min(j,3), channel=channel, **dict(zip(fields,numbers))))
    return pd.DataFrame(out)


def calibrate(d):
    cols = ["tangent_dot","tangent_power","shared"]
    keys = ["stage","channel"]
    file_mean = d.groupby(keys+["condition","file"])[cols].mean()
    avg = file_mean.groupby(keys+["condition"]).mean().groupby(keys).mean()
    scales = np.stack([(avg.tangent_dot/avg.tangent_power.clip(lower=1e-20)).values,
                       ((avg.tangent_dot-avg.shared)/avg.tangent_power.clip(lower=1e-20)).values], -1)
    return scales.reshape(3,2,2)


def apply_scales(d, scales):
    d = d.copy()
    w = scales[d.stage.values-1,d.channel.values]
    d["tangent_gain"] = 2*w[:,0]*d.tangent_dot-w[:,0]**2*d.tangent_power
    d["direct_gain"] = 2*d.direct_dot-d.direct_power
    d["combined_gain"] = d.direct_gain+2*w[:,1]*(d.tangent_dot-d.shared)-w[:,1]**2*d.tangent_power
    d["reversed_gain"] = 2*w[:,0]*d.reversed_dot-w[:,0]**2*d.tangent_power
    return d


def shared_summary(d):
    rows = []
    fields = ["mse", "tangent_gain", "direct_gain", "combined_gain", "reversed_gain",
              "parent_dot", "parent_power", "state_power"]
    for label, data in (("2",d[d.window==2]), ("5",d[d.window==5]), ("2-10",d)):
        re = data.groupby(["role","condition","file"])[fields].mean().groupby(["role","condition"]).mean()
        eq = re.groupby("role").mean().assign(condition="equal_Re").set_index("condition",append=True)
        table = pd.concat((re,eq)).reset_index()
        table["windows"] = label
        for arm in (*COMPONENTS,"reversed"):
            table[arm+"_pct"] = 100*table[arm+"_gain"]/table.mse
        table["parent_cosine"] = table.parent_dot/np.sqrt(table.parent_power*table.state_power).clip(lower=1e-20)
        rows.append(table)
    return pd.concat(rows,ignore_index=True)


class ObserverDraw(SingleDiffusion):
    def begin(self, est, x, component):
        self.est, self.state, self.old, self.j = est, est.initial(x), None, 0
        self.component = component

    def draw(self, h, seeds=None, capture=False):
        if seeds is not None or capture:
            raise ValueError("the observer uses one deterministic native trajectory")
        if self.j and self.component!="direct":
            z = self.est.design(self.state, self.old, h, self.j, True)
            part = self.est.grid.decode(self.est.predict(z, self.j, True))
            direction = torch.cat((torch.zeros_like(part),part),2)
            field, tangent = linearized(super().draw,h,direction)
            self.tangent = wave(tangent)
        else:
            field,_ = super().draw(h)
        self.old = h
        self.j += 1
        return field,[]


class Release:
    def __init__(self, seed, observer, component):
        self.est = Estimate(seed, observer)
        self.est.load(seed)
        self.model = Forecast()
        self.draw = ObserverDraw(self.model.gain.path.native.native)
        self.model.gain.path.native = self.draw
        self.component = component

    @torch.inference_mode()
    def __call__(self, x, horizon, observe=None):
        g = self.model.gain
        g.begin(x, horizon, self.model.mode)
        self.draw.begin(self.est, x, self.component)
        fields = []
        h = x
        for j in range(horizon//20):
            assert torch.equal(h, g.path.strong.h)
            p, features = g.predict(20*j,None,self.model.action)
            v = g.release(20*j,p,features,self.model.cal,self.model.w,self.model.action)
            if j:
                if self.component in ("direct","combined"):
                    z = self.est.design(self.draw.state,h,v,j,False)
                    delta = self.est.grid.decode(self.est.predict(z,j,False))
                else:
                    delta = 0.
                if self.component in ("tangent","combined"):
                    scale = self.est.weights["scale"][min(j,3)-1,:,int(self.component=="combined")]
                    delta = delta+scale.view(1,2,1,1,1)*self.draw.tangent
                v = (v+delta).contiguous()
            assert v.isfinite().all()
            h = g.path.strong.h = v
            fields.append(v)
            if observe is not None:
                observe(20*j,v)
        return torch.cat(fields, 2)


@torch.inference_mode()
def rollout(ds, seed, observer, components):
    records = []
    for component in components:
        release = Release(seed, observer, component)
        calls = []
        hook = release.draw.native.net.net.register_forward_pre_hook(lambda _,args: calls.append(int(args[1][0])))
        try:
            for batch in groups(ds.cases(400,"dev"), 4):
                calls.clear()
                seq = ds.load(batch,400)
                arm = observer+"_"+component
                def score(t,v):
                    record(records,"dipred",seed,"dev",arm,batch,t,v,seq[:,:,20+t:40+t])
                release(seq[:,:,:20].contiguous(),400,score)
                assert calls == [99,66,33,0]*20
        finally:
            hook.remove()
    return pd.DataFrame(records).assign(alpha=1.)


def run(seed, observers):
    reference = Forecast()
    draw = IssuedDraw(reference.gain.path.native.native)
    reference.gain.path.native = draw
    with torch.no_grad():
        source = Bank(reference,draw,Episodes("dipred","fit"),"fit",(seed,))
        dev_data = Episodes("dipred","dev")
        dev = Bank(reference,draw,dev_data,"dev",(42,))
    sampler = SingleDiffusion(draw.native)
    for observer in observers:
        est = Estimate(seed,observer)
        train_idx = case_indices(source,"fit")
        fit_fields(est,source,train_idx)
        fit = propagation_stats(est,sampler,source,train_idx,"fit")
        scales = calibrate(fit)
        np.savez_compressed(weight_path(seed,observer), scale=scales,
                            **{k:v.cpu().numpy() for k,v in est.weights.items()})
        held = propagation_stats(est,sampler,source,case_indices(source,"held"),"held")
        development = propagation_stats(est,sampler,dev,dev.meta.index.to_numpy(),"dev")
        raw = apply_scales(pd.concat((fit,held,development),ignore_index=True),scales)
        tag = f"full_residual_wave_assimilation_{observer}_{seed}"
        raw.to_csv(ROOT/"results"/(tag+"_shared.csv.gz"),index=False)
        table = shared_summary(raw)
        table.to_csv(ROOT/"results"/(tag+"_summary.csv"),index=False)
        print(observer,table.query('condition=="equal_Re" and windows=="2-10"')[
            ["role","parent_cosine","direct_pct","tangent_pct","combined_pct"]].to_string(index=False),flush=True)
        rolls = rollout(dev_data,seed,observer,COMPONENTS)
        rolls.to_csv(ROOT/"results"/(tag+"_closed.csv.gz"),index=False)
        scored = summarize(rolls)
        scored.to_csv(ROOT/"results"/(tag+"_closed_summary.csv"),index=False)
        print(scored.query('condition=="equal_Re" and lo==21 and hi==200')[["arm","mse","gain_pct"]].to_string(index=False),flush=True)


@torch.inference_mode()
def cost(seed):
    ds = Episodes("dipred","dev")
    r = ds.cases(200,"dev")[0]
    prefix = ds.load([r],200)[:,:,:20].contiguous()
    rows = []
    for component in ("corrected",*COMPONENTS):
        if component=="corrected":
            model = Forecast()
            native = model.gain.path.native.native
            params = weight_bytes = 0
        else:
            model = Release(seed,"ordered",component)
            native = model.draw.native
            params = sum(p.numel() for p in model.est.net.parameters())
            weight_bytes = observer_path(seed,True).stat().st_size+weight_path(seed,"ordered").stat().st_size
        calls = []
        hook = native.net.net.register_forward_pre_hook(lambda _,args: calls.append(int(args[1][0])))
        try:
            model(prefix,200)
            assert calls==[99,66,33,0]*10
        finally:
            hook.remove()
        times=[]
        for j in range(12):
            torch.cuda.synchronize()
            if j==2:
                torch.cuda.reset_peak_memory_stats()
            tick=perf_counter()
            model(prefix,200)
            torch.cuda.synchronize()
            if j>=2:
                times.append(1000*(perf_counter()-tick))
        rows.append(dict(component=component,device=torch.cuda.get_device_name(),calls=len(calls),
                         obs_parameters=params, runtime_assets_bytes=weight_bytes, median_ms=float(np.median(times)),
                         peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20))
        del model
    (ROOT/"results"/f"full_residual_wave_assimilation_cost_{seed}.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--observers",nargs="+",default=list(OBSERVERS),choices=OBSERVERS)
    parser.add_argument("--cost",action="store_true")
    args=parser.parse_args()
    configure("cuda")
    if args.cost:
        cost(args.seed)
    else:
        run(args.seed,args.observers)
