"""Offline observability test: can native propagation use the actually measured previous error?"""
import json
import numpy as np
import pandas as pd
import torch
from torch.autograd import forward_ad
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import wave
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


ARMS = {"legal":[0,1,2,3],"past_copy":[0,1,2,3,4],"wave_response":[0,1,2,3,5],
        "mean_response":[0,1,2,3,6],"both_responses":[0,1,2,3,5,6],
        "copy_and_responses":[0,1,2,3,4,5,6],"reverse_responses":[0,1,2,3,7,8]}
WINDOWS = (20,40,80)


def propagated(sampler,h,direction,reference):
    with torch.inference_mode(False),torch.no_grad(),forward_ad.dual_level():
        dual = forward_ad.make_dual(h.contiguous().clone(),direction.contiguous().clone())
        pair,_ = sampler.draw(dual)
        primal,j = forward_ad.unpack_dual(pair)
        err = float((primal-reference).abs().max())
        assert err<5e-6,err
        return j.clone(),err


@torch.inference_mode()
def collect(model,draw,source,role,seed):
    sampler = SingleDiffusion(draw.native)
    rows,grams = [],[]
    max_err = 0.
    for batch in groups(source.cases(200,role,seed),4):
        s = source.load(batch,100)
        x = s[:,:,:20].contiguous()
        last = x
        frozen = []
        labels = []
        def count(_,args):
            labels.append(int(args[1][0]))
        def issued(t,h,p):
            nonlocal last
            assert torch.equal(h,last)
            last = p
            frozen.append((t,h,draw.field,p))
        hook = draw.native.net.net.register_forward_pre_hook(count)
        try:
            if role=="fit":
                predict_without_source_donors(model,x,5,batch,issued)
            else:
                model(x,100,observe=issued)
        finally:
            hook.remove()
        assert labels==[99,66,33,0]*5
        # The strong trajectory is complete before any actual past error is constructed.
        extra_labels = []
        def extra(_,args):
            extra_labels.append(int(args[1][0]))
        hook = sampler.native.net.net.register_forward_pre_hook(extra)
        try:
            for t,h,b,p in frozen:
                if t not in WINDOWS:
                    continue
                before = frozen[t//20-1]
                old_error = s[:,:,t:t+20]-before[3]
                e = s[:,:,20+t:40+t]-p
                prev = wave(old_error)
                mean = old_error.mean(2,keepdim=True).expand_as(old_error)
                rw,err_w = propagated(sampler,h,prev,b)
                rm,err_m = propagated(sampler,h,mean,b)
                max_err = max(max_err,err_w,err_m)
                known = before[3]-before[2]
                for kind,fields in (
                    ("wave",[wave(p),wave(b),wave(h),wave(known),prev,wave(rw),wave(rm),
                             wave(rw).flip(2),wave(rm).flip(2),wave(e)]),
                    ("drift",[p-h,b-h,h-x,known,old_error,rw,rm,rw.flip(2),rm.flip(2),e-old_error])):
                    if kind=="drift":
                        fields = [v.mean(2,keepdim=True) for v in fields]
                    z = torch.cat(fields,1).flatten(2).double()
                    grams.append((z@z.transpose(1,2)/z.size(2)).cpu().numpy())
                    vals = torch.stack((e.square().mean((1,2,3,4)),(prev*wave(known)).mean((1,2,3,4)),
                                        prev.square().mean((1,2,3,4)),wave(known).square().mean((1,2,3,4))),1)
                    for r,(mse,dot,truth,signal) in zip(batch,vals.cpu().tolist()):
                        rows.append(dict(role=role,seed=seed,t=t,file=r["file"],condition=r["re"],origin=r["start"],
                                         kind=kind,mse=mse,past_dot=dot,past_truth=truth,past_signal=signal))
        finally:
            hook.remove()
        assert extra_labels==[99,66,33,0]*2*len(WINDOWS)
    return pd.DataFrame(rows),np.concatenate(grams),max_err


def fit(d,m):
    regimes = sorted(d[d.role=="fit"].condition.unique())
    rows,weights = [],[]
    for (kind,t),g in d.groupby(["kind","t"]):
        for fold in range(6):
            held = regimes[fold::5] if fold<5 else []
            train = g[(g.role=="fit")&~g.condition.isin(held)]
            test = g[(g.role=="fit")&g.condition.isin(held)] if fold<5 else g[g.role=="dev"]
            mass = 1/(train.groupby("file").file.transform("size")*train.groupby("condition").file.transform("nunique")*
                      train.condition.nunique())
            cov = np.einsum("i,ijk->jk",mass.to_numpy(),m[train.index])
            mat = m[test.index]
            for arm,blocks in ARMS.items():
                if arm=="reverse_responses" and kind=="drift":
                    continue
                ix = [2*k+c for k in blocks for c in (0,1)]
                xx = cov[np.ix_(ix,ix)]
                ridge = .03*np.maximum(xx.diagonal(),xx.diagonal().mean()*.001)
                w = np.linalg.solve(xx+np.diag(ridge)+np.eye(len(ix))*1e-16,cov[ix,-2:])
                dot = .5*np.einsum("fc,nfc->n",w,mat[:,ix,-2:])
                power = .5*np.einsum("fc,nfg,gc->n",w,mat[:,ix][:,:,ix],w)
                target = .5*np.trace(mat[:,-2:,-2:],axis1=1,axis2=2)
                rows.append(test.assign(fold=fold,arm=arm,dot=dot,power=power,truth=target,gain=2*dot-power))
                weights.append(dict(seed=int(train.seed.iloc[0]),kind=kind,t=int(t),held_Re=held,
                                    arm=arm,weights=w.tolist()))
    return pd.concat(rows,ignore_index=True),weights


def summary(d):
    keys = ["role","seed","arm","t","kind"]
    fields = ["mse","dot","power","truth","gain","past_dot","past_truth","past_signal"]
    re = d.groupby(keys+["condition","file"])[fields].mean().groupby(keys+["condition"]).mean()
    macro = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s = pd.concat((re,macro)).reset_index()
    s["target_gain_pct"] = 100*s.gain/s.truth
    s["wave_full_mse_gain_pct"] = np.where(s.kind=="wave",100*s.gain/s.mse,np.nan)
    s["past_cosine"] = s.past_dot/np.sqrt(s.past_truth*s.past_signal).clip(lower=1e-20)
    return s


if __name__=="__main__":
    configure("cuda")
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    source,dev = Episodes("dipred","fit"),Episodes("dipred","dev")
    dv,dm,err = collect(model,draw,dev,"dev",42)
    out,weights,errors = [],[],[err]
    for seed in (42,7):
        rows,m,err = collect(model,draw,source,"fit",seed)
        ds = pd.concat((rows,dv.assign(seed=seed)),ignore_index=True)
        part,fitted = fit(ds,np.concatenate((m,dm)))
        out.append(part)
        weights.extend(fitted)
        errors.append(err)
    p = ROOT/"results"
    data = pd.concat(out,ignore_index=True)
    data.to_csv(p/"full_residual_tangent_state_records.csv.gz",index=False)
    s = summary(data)
    s.to_csv(p/"full_residual_tangent_state_summary.csv",index=False)
    (ROOT/"weights/full_residual_tangent_state.json").write_text(json.dumps(weights,separators=(",",":"))+"\n")
    count = 2*len(source.cases(200,"fit"))+len(dev.cases(200,"dev"))
    (p/"full_residual_tangent_state_audit.json").write_text(json.dumps(dict(raw_history_max_abs=errors,
        cases=count,original_windows=5*count,offline_tangent_windows=2*len(WINDOWS)*count,
        labels_per_call=[99,66,33,0],forecast_finished_before_labels=True),indent=2)+"\n")
    print(s.query('condition=="equal_Re" and kind=="wave" and t==20').pivot_table(
        index=["role","seed"],columns="arm",values="wave_full_mse_gain_pct").round(4).to_string())
