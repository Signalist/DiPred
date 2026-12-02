"""Source-only control: can a law fitted on a disjoint portion of the very same record forecast its large waves?"""
import numpy as np
import pandas as pd
import torch
from .data import Episodes, ROOT, groups
from .full_residual_matched_age import predict_without_source_donors
from .full_residual_native_tangent import linearized, wave
from .full_residual_spatial_response import cosine_basis, load_readouts
from .full_residual_wave_observer import CoarseGrid, Coefficients
from .single_diffusion import SingleDiffusion
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


GAPS = (0, 10, 30, 70)
REGULARIZATION = .20


def examples(sequence, starts, grid, temporal, output_time, gap):
    # Keep the spatial map only at wavelengths >=16 in the inputs; output spans all wavelengths >=8.
    ky, kx = torch.where(grid.mask)
    coarse = ((ky.double()/64).square() + (kx.double()/128).square() <= 1/16**2).repeat(2)
    x = sequence[starts[:,None]+torch.arange(20,device="cuda")]
    x = x-x.mean(1,keepdim=True)
    scale = x.square().mean((1,2),keepdim=True).sqrt().clamp_min(.003)
    features = (temporal@(x[:,:,coarse]/scale)).flatten(1).double()
    target = sequence[starts[:,None]+20+gap+torch.arange(10,device="cuda")]
    target = target-target.mean(1,keepdim=True)
    labels = (output_time@(target/scale)).flatten(1).double()
    return features, labels, scale, target


def moments(x,y):
    return torch.cat((x.T@x, x.T@y),1)/len(x)


def solve(m, prior=None):
    size = m.size(0)
    xx, xy = m[:,:size], m[:,size:]
    ridge = REGULARIZATION*torch.maximum(xx.diag(),xx.diag().mean()*.01)+1e-9
    if prior is not None:
        xy = xy+ridge[:,None]*prior
    return torch.linalg.solve(xx+ridge.diag(),xy)


def fit_leading_coordinates(x, y, rank):
    # Limit estimation to the energetic delay coordinates of the independent training half.
    # Temporal mean removal in examples prevents persistent spatial geometry from dominating this fit.
    _, singular, vh = torch.linalg.svd(x, full_matrices=False)
    axes = vh[:rank].T
    reduced = x @ axes
    return axes @ solve(moments(reduced, y))


def summarized(rows, keys):
    cols = [k for k in ("power","mse","dot","pred_power","scaled_gain","parent_truth","parent_est","parent_dot","child_mse","child_gain") if k in rows]
    re = rows.groupby(keys+["condition","file"])[cols].mean().groupby(keys+["condition"]).mean()
    macro = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    d = pd.concat((re,macro)).reset_index()
    d["physical_skill_pct"] = 100*(1-d.mse/d.power)
    if "dot" in d:
        d["physical_cosine"] = d["dot"]/np.sqrt(d.pred_power*d.power).clip(lower=1e-20)
    if "scaled_gain" in d:
        d["scaled_skill_pct"] = 100*d.scaled_gain/d.power
    if "parent_dot" in d:
        d["parent_cosine"] = d.parent_dot/np.sqrt(d.parent_truth*d.parent_est).clip(lower=1e-20)
        d["child_gain_pct"] = 100*d.child_gain/d.child_mse
    return d


@torch.inference_mode()
def main():
    grid = CoarseGrid().cuda()
    source = Episodes("dipred","fit")
    data = Coefficients(source,grid)
    temporal = cosine_basis(20,"cuda")[1:6].float()
    output_time = cosine_basis(10,"cuda")[1:].float()
    regimes = sorted({r["re"] for r in source.rows})
    held = regimes[2::3]
    shared, specific, reduced = {}, {}, {}
    for gap in GAPS:
        per_re = {}
        for i,r in enumerate(source.rows):
            if r["re"] in held:
                continue
            starts = torch.arange(0,data.lengths[i]-20-gap-10+1,3,device="cuda")
            x,y,_,_ = examples(data.arrays[i],starts,grid,temporal,output_time,gap)
            per_re.setdefault(r["re"],[]).append(moments(x,y))
        shared[gap] = solve(torch.stack([torch.stack(v).mean(0) for v in per_re.values()]).mean(0))
        for i,r in enumerate(source.rows):
            if r["re"] not in held:
                continue
            middle = data.lengths[i]//2
            for half,(lo,hi) in enumerate(((0,middle),(middle,data.lengths[i]))):
                starts = torch.arange(lo,hi-20-gap-10+1,device="cuda")
                x,y,_,_ = examples(data.arrays[i],starts,grid,temporal,output_time,gap)
                specific[i,gap,half] = solve(moments(x,y),shared[gap])
                reduced[i,gap,half] = fit_leading_coordinates(x,y,12)
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    sampler = SingleDiffusion(draw.native)
    weights = load_readouts()
    dense_rows, actions = [], []
    for i,r in enumerate(source.rows):
        if r["re"] not in held:
            continue
        middle = data.lengths[i]//2
        for half,(lo,hi) in enumerate(((0,middle),(middle,data.lengths[i]))):
            limits = (middle,data.lengths[i]) if half==0 else (0,middle)
            assert limits[0]>=hi or limits[1]<=lo
            origins = np.linspace(lo,hi-120,4).astype(int)
            batch = [dict(r,start=int(start)) for start in origins]
            seq = source.load(batch,100)
            snapshots = []
            def seen(t,h,p):
                assert torch.equal(h, seq[:,:,:20] if t==0 else snapshots[-1][2])
                snapshots.append((h,draw.field,p))
            predict_without_source_donors(model,seq[:,:,:20].contiguous(),5,batch,seen)
            fold = regimes.index(r["re"])%5
            for gap in GAPS:
                fits = {"pooled":shared[gap], "same_record":specific[i,gap,1-half],
                        "same_record_rank12":reduced[i,gap,1-half]}
                starts = torch.arange(lo,hi-20-gap-10+1,4,device="cuda")
                features, _, scale, target = examples(data.arrays[i],starts,grid,temporal,output_time,gap)
                x, _, s, measured = examples(data.arrays[i],torch.as_tensor(origins,device="cuda"),
                                               grid,temporal,output_time,gap)
                def predict(v, factor, w):
                    coeff = (v@w).float().reshape(len(v),9,grid.n_coeff)
                    return (output_time.T@coeff)*factor
                for arm,w in fits.items():
                    all_pred = predict(features,scale,w)
                    scores = torch.stack((target.square().mean((1,2)), (target-all_pred).square().mean((1,2)),
                                          (target*all_pred).mean((1,2)), all_pred.square().mean((1,2))),1)
                    for start,(power,mse,dot,pred_power) in zip(starts.tolist(),scores.tolist()):
                        dense_rows.append(dict(file=r["file"], condition=r["re"], half=half, start=start,
                                               train_lo=limits[0] if arm=="same_record" else -1,
                                               train_hi=limits[1] if arm=="same_record" else -1, arm=arm,
                                               gap=gap,power=power,mse=mse,dot=dot,pred_power=pred_power))
                    if gap not in (10,70):
                        continue
                    j = (gap+10)//20
                    h,b,p = snapshots[j]
                    issued = grid.encode(wave(h[:,:,10:]))
                    truth = measured-issued
                    predicted = predict(x,s,w)
                    err = (seq[:,:,20*(j+1):20*(j+2)]-p).double()
                    context = torch.cat((wave(p).flatten(1,2),wave(b).flatten(1,2)),1).flatten(2).double()
                    for pair,field in (("correct_origin",predicted),("other_origin",predicted.roll(1,0))):
                        q = field-issued
                        part = grid.decode(q)
                        v,jvp = linearized(sampler.draw,h,torch.cat((torch.zeros_like(part),part),2))
                        torch.testing.assert_close(v,b,atol=5e-6,rtol=0)
                        feats = torch.cat((context,wave(jvp).flatten(1,2).flatten(2).double()),1)
                        for seed in (42,7):
                            pred = (weights[seed,20*j,fold]@feats).reshape_as(err)
                            values = dict(dot=(field*measured).mean((1,2)),pred_power=field.square().mean((1,2)),power=measured.square().mean((1,2)), mse=(field-measured).square().mean((1,2)),
                                          parent_truth=truth.square().mean((1,2)),parent_est=q.square().mean((1,2)),
                                          parent_dot=(truth*q).mean((1,2)),child_mse=err.square().mean((1,2,3,4)),
                                          child_gain=(err.square()-(err-pred).square()).mean((1,2,3,4)))
                            for start,row in zip(origins,torch.stack(list(values.values()),1).tolist()):
                                actions.append(dict(file=r["file"], condition=r["re"], half=half, start=int(start),
                                                    gap=gap, arm=arm, pair=pair, seed=seed, **dict(zip(values,row))))
    root = ROOT/"results"
    d = pd.DataFrame(dense_rows)
    # Scale each held Re using the other two source Re, never its own test half.
    calibrated = []
    for condition,part in d.groupby("condition"):
        keys = ["arm","gap"]
        train = d[d.condition!=condition].groupby(keys+["condition","file"])[["dot","pred_power"]].mean()
        avg = train.groupby(keys+["condition"]).mean().groupby(keys).mean()
        scale = (avg["dot"]/avg.pred_power.clip(lower=1e-20)).rename("cross_Re_scale")
        part = part.join(scale,on=keys)
        part["scaled_gain"] = 2*part.cross_Re_scale*part["dot"]-part.cross_Re_scale**2*part.pred_power
        calibrated.append(part)
    d = pd.concat(calibrated,ignore_index=True)
    d.to_csv(root/"full_residual_record_law_dense.csv.gz",index=False)
    summarized(d,["gap","arm"]).to_csv(root/"full_residual_record_law_dense_summary.csv",index=False)
    a = pd.DataFrame(actions)
    a.to_csv(root/"full_residual_record_law_actions.csv.gz",index=False)
    table = summarized(a,["gap","arm","pair","seed"])
    table.to_csv(root/"full_residual_record_law_actions_summary.csv",index=False)
    print(table.query('condition=="equal_Re" and seed==42')[[
        "gap","arm","pair","physical_skill_pct","parent_cosine","child_gain_pct"]].round(3).to_string(index=False))


if __name__=="__main__":
    configure("cuda")
    main()
