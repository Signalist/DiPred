"""Measure a supervised full model's incremental wave information on strong-model inputs."""
import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual import FullResidual, weights
from .full_residual_matched_age import predict_without_source_donors
from .single_forecast import Forecast
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


def wave(v):
    return v-v.mean(2,keepdim=True)


def components(estimate, strong):
    base = wave(strong)
    diff = wave(estimate)-base
    dims = (2,3,4)
    scale = (diff*base).sum(dims,keepdim=True)/base.square().sum(dims,keepdim=True).clamp_min(1e-18)
    amplitude = scale*base
    direction = diff-amplitude
    return {"replace_wave":diff,"amplitude":amplitude,"direction":direction,
            "reverse_direction":direction.flip(2)}


@torch.inference_mode()
def measure():
    model = Forecast()
    draw = IssuedDraw(model.gain.path.native.native)
    model.gain.path.native = draw
    nets = {}
    for k in ("matched","coupled","timing"):
        ck = torch.load(weights(32,"temporal","direct",42,"decoderrate"+k+"prefix"),map_location="cuda")
        net = FullResidual(32,"temporal",architecture="decoder").cuda().eval()
        net.load_state_dict(ck["model"])
        nets[k] = net
    records = []
    for role in ("fit","dev"):
        ds = Episodes("dipred",role)
        cases = ds.cases(200,role,42)
        for batch in groups(cases,5):
            seq = ds.load(batch,200)
            x = seq[:,:,:20].contiguous()
            contexts = {k:net.prepare(x) for k,net in nets.items()}
            history = x
            feature = None
            nfeatures = 0
            labels = []
            def decoder(module,args):
                nonlocal feature,nfeatures
                feature = args[0]
                nfeatures += 1
            def denoiser(module,args):
                labels.append(int(args[1][0]))
            def emitted(t,h,p):
                nonlocal history
                assert torch.equal(h,history) and nfeatures==4*(1+t//20)
                history = p
                b = draw.field
                alternatives = {}
                for k,net in nets.items():
                    a,c = net(contexts[k],h,b,t,feature)
                    alternatives[k] = b+a+c
                e = seq[:,:,t+20:t+40]-p
                mse = e.square().mean((1,2,3,4))
                for k,estimate in alternatives.items():
                    parts = components(estimate,p)
                    check = (parts["amplitude"]*parts["direction"]).mean((1,2,3,4)).abs()
                    assert bool((check < 1e-9).all())
                    for kind,v in parts.items():
                        cross = (e*v).mean((1,2,3,4))
                        power = v.square().mean((1,2,3,4))
                        vals = torch.stack([mse,cross,power],1).cpu().tolist()
                        for row,(base,cov,norm) in zip(batch,vals):
                            records.append(dict(role=role,source_mode=k,component=kind,t=t,
                                                file=row["file"],condition=row["re"],origin=row["start"],
                                                mse=base,cross=cov,power=norm))
            hooks = [draw.native.net.net.out.register_forward_pre_hook(decoder),
                     draw.native.net.net.register_forward_pre_hook(denoiser)]
            try:
                if role=="fit":
                    predict_without_source_donors(model,x,10,batch,emitted)
                else:
                    model(x,200,observe=emitted)
            finally:
                for hook in hooks:
                    hook.remove()
            assert labels==[99,66,33,0]*10
        print(role, "matched histories",len(cases),flush=True)
        del ds
    return pd.DataFrame(records)


def score(d):
    d = d.copy()
    d["stage"] = np.select([d.t==0,d.t==20,d.t==40],[1,2,3],default=4)
    keys = ["source_mode","component","stage"]
    m = d[d.role=="fit"].groupby(keys+["condition","file"])[["cross","power"]].mean().groupby(
        keys+["condition"]).mean().groupby(keys).mean()
    alpha = (m.cross/m.power.clip(lower=1e-15)).rename("source_alpha")
    z = d.join(alpha,on=keys)
    z["added_mse_reduction"] = 2*z.cross-z.power
    z["scaled_mse_reduction"] = 2*z.source_alpha*z.cross-z.source_alpha**2*z.power
    z.to_csv(ROOT/"results/full_residual_shared_wave_records.csv.gz",index=False)
    rows = []
    cols = ["mse","cross","power","added_mse_reduction","scaled_mse_reduction"]
    by = ["source_mode","component","role"]
    for low,high in ((1,20),(21,40),(41,60),(21,200),(161,200)):
        q = z[(z.t>=low-1)&(z.t<high)]
        per_re = q.groupby(by+["condition","file"])[cols].mean().groupby(by+["condition"]).mean()
        macro = per_re.groupby(by).mean().assign(condition="equal_Re").set_index("condition",append=True)
        rows.append(pd.concat([per_re,macro]).reset_index().assign(lo=low,hi=high))
    s = pd.concat(rows,ignore_index=True)
    s["unit_gain_pct"] = 100*s.added_mse_reduction/s.mse
    s["source_scaled_gain_pct"] = 100*s.scaled_mse_reduction/s.mse
    s.to_csv(ROOT/"results/full_residual_shared_wave_summary.csv",index=False)
    print(s.query('role=="dev" and condition=="equal_Re" and lo==21 and hi==200')[
        ["source_mode","component","unit_gain_pct","source_scaled_gain_pct"]].round(5).to_string(index=False))


if __name__=="__main__":
    configure("cuda")
    score(measure())
