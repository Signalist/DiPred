"""Measure the native and complete Corrector response to joint physical parent-error perturbations."""
import json

import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import wave
from .full_residual_wave_observer import CoarseGrid
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


FIELDS = ("issued","native","odd","even","independent","interaction","reversed","truth")
ARMS = {"current":(), "odd":("odd",), "even":("even",), "independent":("independent",),
        "interaction":("interaction",), "separate":("independent","interaction"),
        "reversed":("reversed",), "odd_even":("odd","even")}


def orthogonal_wave(z,p):
    ac = wave(z)
    ref = wave(p)
    dims = (2,3,4)
    return ac - ref*((ref*ac).sum(dims,keepdim=True)/ref.square().sum(dims,keepdim=True).clamp_min(1e-18))


def sign_parts(pair, split_pair, base):
    high, low = [v.double() for v in pair]
    cross_high, cross_low = [v.double() for v in split_pair]
    odd = (high-low)/2
    even = (high+low)/2-base.double()
    independent = (high+low+cross_high+cross_low)/4-base.double()
    interaction = (high+low-cross_high-cross_low)/4
    torch.testing.assert_close(independent+interaction, even)
    return odd,even,independent,interaction


@torch.inference_mode()
def collect(ds, role, seed, model, draw, grid):
    matrices, rows = [], []
    count = dict(forecast_windows=0, fixed_history_replays=0, perturbed_windows=0, max_replay_difference=0.)
    for batch in groups(ds.cases(200,role,seed),4 if role=="fit" else 2):
        assert len({r["file"] for r in batch})==1
        seq = ds.load(batch,100)
        x = seq[:,:,:20].contiguous()
        past = []
        def observed(t,h,p):
            assert torch.equal(h, past[-1][2] if past else x)
            past.append((h,draw.field,p))
        if role=="fit":
            predict_without_source_donors(model,x,5,batch,observed)
        else:
            model(x,100,observe=observed)
        count["forecast_windows"] += len(batch)*5
        # All five autonomous fields have already been released. Replays keep the initial condition,
        # donor context and time index; only the velocity history of this particular transition changes.
        g = model.gain
        for j in (1,4):
            h,b,p = past[j]
            t = 20*j
            def replay(history):
                g.path.strong.h = history.contiguous()
                raw,f = g.predict(t,None,model.action)
                out = g.release(t,raw,f,model.cal,model.w,model.action)
                return draw.field,out
            def check():
                nr,cr = replay(h)
                difference = max(float((nr-b).abs().max()),float((cr-p).abs().max()))
                assert difference<5e-6, difference
                count["max_replay_difference"] = max(count["max_replay_difference"],difference)
                count["fixed_history_replays"] += len(batch)
            check()
            y = seq[:,:,t+20:t+40]-p
            def coarse(v):
                return grid.decode(grid.encode(wave(v)))
            measured = coarse((seq[:,:,t:t+20]-h)[:,:,10:])
            directions = {"measured":measured, "other_origin":measured.roll(1,0),
                          "initial":coarse(x[:,:,10:]), "issued":coarse(h[:,:,10:])}
            for name,q in directions.items():
                zeros = torch.zeros_like(q)
                first, second = q.chunk(2,2)
                # (++), (--), (+-), (-+) preserve both five-frame marginal distributions exactly.
                same = torch.cat((zeros,q),2)
                alternate = torch.cat((zeros,first,-second),2)
                pair = [replay(h+same),replay(h-same)]
                different = [replay(h+alternate),replay(h-alternate)]
                count["perturbed_windows"] += 4*len(batch)
                for idx,(response,reference) in enumerate((("native",b),("corrected",p))):
                    o,ev,ind,inter = sign_parts([val[idx] for val in pair],[val[idx] for val in different],reference)
                    for projection in ("wave","orthogonal_wave"):
                        def project(v):
                            return wave(v) if projection=="wave" else orthogonal_wave(v,p.double())
                        z = torch.cat([wave(p),wave(b),*[project(v) for v in (o,ev,ind,inter,inter.flip(2))],
                                       wave(y)],1).flatten(2).double()
                        mat = z@z.transpose(1,2)/z.size(2)
                        matrices.extend(mat.cpu().numpy())
                        for case,mse in zip(batch,y.double().square().mean((1,2,3,4)).tolist()):
                            rows.append(dict(role=role,origin_seed=seed,file=case["file"],origin=case["start"],
                                             condition=case["re"],window=j+1,driver=name,response=response,
                                             projection=projection,mse=mse))
            check()
    return pd.DataFrame(rows), np.stack(matrices), count


def solve(rows, grams):
    records = []
    regimes = sorted(rows[rows.role=="fit"].condition.unique())
    keys = ["window","driver","response","projection"]
    target = slice(-2,None)
    for _,part in rows.groupby(keys):
        for fold in range(6):
            excluded = regimes[fold::5] if fold<5 else []
            fit = part[(part.role=="fit") & ~part.condition.isin(excluded)]
            test = part[(part.role=="fit") & part.condition.isin(excluded)] if fold<5 else part[part.role=="dev"]
            assert not set(test.file)&set(fit.file)
            freq = fit.groupby("file").file.transform("size")*fit.groupby("condition").file.transform("nunique")
            m = np.average(grams[fit.index],axis=0,weights=1/freq)
            for arm,fields in ARMS.items():
                blocks = ["issued","native",*fields]
                ids = [2*FIELDS.index(key)+i for key in blocks for i in (0,1)]
                xx = m[np.ix_(ids,ids)]
                diag = xx.diagonal()
                # Relative ridge per measurement type (the mixed interaction is physically much smaller).
                ridge = .035*np.maximum(diag, 1e-18)
                w = np.linalg.solve(xx+np.diag(ridge),m[ids,target])
                a = grams[test.index][:,ids]
                dot = np.einsum("fc,nfc->n",w,a[:,:,target])/2
                power = np.einsum("nfg,gc,fc->n",a[:,:,ids],w,w,optimize=True)/2
                raw_inter = grams[test.index,10:12,10:12].diagonal(axis1=1,axis2=2).mean(1)
                records.append(test.assign(fold=fold,arm=arm,gain=2*dot-power,fit_power=power,
                                           interaction_power=raw_inter))
    return pd.concat(records,ignore_index=True)


def summarize(d):
    keys = ["origin_seed","role","window","driver","response","projection","arm"]
    cols = ["gain","fit_power","interaction_power","mse"]
    re = d.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    eq = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    table = pd.concat((re,eq)).reset_index()
    table["gain_pct"] = 100*table.gain/table.mse
    indexes = [k for k in keys if k!="arm"]+["condition"]
    baseline = table[table.arm=="current"].set_index(indexes).gain_pct.rename("current_pct")
    table = table.join(baseline,on=indexes)
    table["increment_pct"] = table.gain_pct-table.current_pct
    return table


if __name__=="__main__":
    configure("cuda")
    src,dev = Episodes("dipred","fit"), Episodes("dipred","dev")
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    grid = CoarseGrid().cuda()
    outcomes, audit = [], {}
    dr, dm, audit["dev"] = collect(dev,"dev",42,model,draw,grid)
    for seed in (42,7):
        sr, sm, audit[str(seed)] = collect(src,"fit",seed,model,draw,grid)
        records = pd.concat((sr,dr.assign(origin_seed=seed)),ignore_index=True)
        outcomes.append(solve(records,np.concatenate((sm,dm))))
        print("finished",seed,flush=True)
    d = pd.concat(outcomes,ignore_index=True)
    root = ROOT/"results"
    d.to_csv(root/"full_residual_joint_response_records.csv.gz",index=False)
    table = summarize(d)
    table.to_csv(root/"full_residual_joint_response_summary.csv",index=False)
    (root/"full_residual_joint_response_audit.json").write_text(json.dumps(audit,indent=2)+"\n")
    print(table.query('role=="dev" and projection=="wave" and condition=="equal_Re" and window==2 and origin_seed==42'
                      ).pivot_table(index=["driver","response"],columns="arm",values="increment_pct").round(3))
