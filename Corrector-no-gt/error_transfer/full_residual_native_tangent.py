"""Differentiate the single native trajectory along the last known, actually issued correction."""
import json
import numpy as np
import pandas as pd
import torch
from torch.autograd import forward_ad
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from wake_audit.evaluate import configure


def wave(x):
    return x-x.mean(2,keepdim=True)


def linearized(draw,h,direction):
    with torch.inference_mode(False),torch.no_grad(),forward_ad.dual_level():
        dual = forward_ad.make_dual(h.contiguous().clone(),direction.contiguous().clone())
        result,_ = draw(dual)
        primal,derivative = forward_ad.unpack_dual(result)
        return primal.clone(),derivative.clone()


class TangentDraw(SingleDiffusion):
    def reset(self):
        self.field = None
        self.direction = None
        self.response = None

    def draw(self,h,seeds=None,capture=False):
        if seeds is not None or capture:
            raise ValueError("this diagnostic uses the original deterministic rollout")
        if self.field is None:
            self.field,_ = super().draw(h)
        else:
            self.prior_correction = h-self.field
            self.direction = wave(self.prior_correction)
            self.field,self.response = linearized(super().draw,h,self.direction)
        return self.field,[]


@torch.inference_mode()
def collect(model,draw,ds,role,seed):
    rows,matrices = [],[]
    difference = 0.
    sampler = SingleDiffusion(draw.native)
    for batch in groups(ds.cases(200,role,seed),4):
        seq = ds.load(batch,200)
        prefix = seq[:,:,:20].contiguous()
        draw.reset()
        labels = []
        last = prefix
        snapshots = []
        def step(_,args):
            labels.append(int(args[1][0]))
        def visit(t,h,p):
            nonlocal last
            assert torch.equal(last,h)
            last = p
            snapshots.append((h,p,draw.field,draw.direction,draw.response))
        hook = draw.native.net.net.register_forward_pre_hook(step)
        try:
            if role=="fit":
                predict_without_source_donors(model,prefix,10,batch,visit)
            else:
                model(prefix,200,observe=visit)
        finally:
            hook.remove()
        assert labels==[99,66,33,0]*10
        # The control always differentiates at the exact same stored history as the
        # actual release, so two independent strong rollouts cannot slowly diverge.
        labels.clear()
        hook = sampler.native.net.net.register_forward_pre_hook(step)
        try:
            for j in range(1,10):
                t = 20*j
                h,p,b,direction,ordered = snapshots[j]
                prior_correction = h-snapshots[j-1][2]
                e = seq[:,:,20+t:40+t]-p
                previous_error = seq[:,:,t:t+20]-h
                primal,reversed_parent = linearized(sampler.draw,h,direction.flip(2))
                difference = max(difference,float((primal-b).abs().max()))
                for parent,now in (("forward",ordered),("reverse",reversed_parent)):
                    def slow(v):
                        return v.mean(2,keepdim=True)
                    values = [
                        ("wave",[wave(p),wave(b),wave(h),direction,wave(now),wave(now).flip(2),wave(e)]),
                        ("drift",[slow(p-h),slow(b-h),slow(h-prefix),slow(prior_correction),
                                  slow(now),slow(now),slow(e-previous_error)])]
                    for kind,fields in values:
                        stacked = torch.cat(fields,1).flatten(2).double()
                        matrices.append((stacked@stacked.transpose(1,2)/stacked.size(2)).cpu().numpy())
                        for row,base in zip(batch,e.square().mean((1,2,3,4)).tolist()):
                            rows.append(dict(role=role,seed=seed,t=t,stage=min(t//20,3),file=row["file"],
                                             condition=row["re"],origin=row["start"],kind=kind,mse=base,
                                             parent_order=parent))
        finally:
            hook.remove()
        assert labels==[99,66,33,0]*9
    assert difference<5e-6,difference
    return pd.DataFrame(rows),np.concatenate(matrices),difference


def score(d,m):
    out,weights = [],[]
    regs = sorted(d[d.role=="fit"].condition.unique())
    for (parent,kind,stage),g in d.groupby(["parent_order","kind","stage"]):
        for fold in range(6):
            held = regs[fold::5] if fold<5 else []
            train = g[(g.role=="fit")&~g.condition.isin(held)]
            test = g[(g.role=="fit")&g.condition.isin(held)] if fold<5 else g[g.role=="dev"]
            q = 1/(train.groupby("file").file.transform("size")*train.groupby("condition").file.transform("nunique")*
                   train.condition.nunique())
            s = np.einsum("i,ijk->jk",q.to_numpy(),m[train.index])
            arms = {"current":list(range(4)),"history":list(range(8)),"propagated":list(range(10))}
            if kind=="wave":
                arms["output_reverse"] = list(range(8))+[10,11]
            for name,ids in arms.items():
                xx = s[np.ix_(ids,ids)]
                ridge = .03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
                w = np.linalg.solve(xx+np.diag(ridge)+np.eye(len(ids))*1e-16,s[ids,-2:])
                z = m[test.index]
                dot = .5*np.einsum("fc,nfc->n",w,z[:,ids,-2:])
                power = .5*np.einsum("fc,nfg,gc->n",w,z[:,ids][:,:,ids],w)
                truth = .5*np.trace(z[:,-2:,-2:],axis1=1,axis2=2)
                out.append(test.assign(arm=name,fold=fold,truth=truth,dot=dot,power=power,gain=2*dot-power))
                weights.append(dict(parent_order=parent,kind=kind,stage=int(stage),seed=int(train.seed.iloc[0]),
                                    arm=name,held_Re=held,coefficients=w.tolist()))
    return pd.concat(out,ignore_index=True),weights


def summary(d):
    keys = ["role","seed","kind","parent_order","arm"]
    rows = []
    for lo,hi in ((21,40),(41,60),(61,100),(161,200),(21,200)):
        g = d[(d.t>=lo-1)&(d.t<hi)]
        re = g.groupby(keys+["condition","file"])[["mse","truth","dot","power","gain"]].mean().groupby(
            keys+["condition"]).mean()
        macro = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        rows.append(pd.concat((re,macro)).reset_index().assign(lo=lo,hi=hi))
    s = pd.concat(rows,ignore_index=True)
    s["target_gain_pct"] = 100*s.gain/s.truth
    s["wave_full_mse_gain_pct"] = np.where(s.kind=="wave",100*s.gain/s.mse,np.nan)
    return s


if __name__=="__main__":
    configure("cuda")
    model = Forecast()
    draw = TangentDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    source,dev = Episodes("dipred","fit"),Episodes("dipred","dev")
    ds,dm,err = collect(model,draw,dev,"dev",42)
    records,fits,checks = [],[],[err]
    for seed in (42,7):
        rows,m,err = collect(model,draw,source,"fit",seed)
        checks.append(err)
        d = pd.concat((rows,ds.assign(seed=seed)),ignore_index=True)
        tested,ws = score(d,np.concatenate((m,dm)))
        records.append(tested)
        fits.extend(ws)
        print("completed source origin seed",seed,flush=True)
    path = ROOT/"results"
    d = pd.concat(records,ignore_index=True)
    d.to_csv(path/"full_residual_native_tangent_records.csv.gz",index=False)
    s = summary(d)
    s.to_csv(path/"full_residual_native_tangent_summary.csv",index=False)
    (ROOT/"weights/full_residual_native_tangent.json").write_text(json.dumps(fits,separators=(",",":"))+"\n")
    (path/"full_residual_native_tangent_paths.json").write_text(json.dumps(dict(max_primal_differences=checks,
        labels_per_window=[99,66,33,0],windows=10,source_cases_per_seed=len(source.cases(200,"fit")),
        source_origin_seeds=[42,7],dev_cases=len(dev.cases(200,"dev")),primary_windows_per_case=10,offline_reversed_tangent_windows_per_case=9),indent=2)+"\n")
    print(s.query('condition=="equal_Re" and kind=="wave" and parent_order=="forward" and lo==21').pivot_table(
        index=["role","seed","hi"],columns="arm",values="wave_full_mse_gain_pct").round(4).to_string())
