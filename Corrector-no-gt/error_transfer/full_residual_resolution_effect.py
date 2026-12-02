"""Locate physical-time gains in complete rollouts and on a single shared strong trajectory."""
import numpy as np
import pandas as pd
import torch

from .data import Episodes, ROOT, groups
from .full_residual_score import build
from .stacked_transport import IssuedDraw
from wake_audit.evaluate import configure


MODELS = {
    "ordered":"32-temporal-direct-42-resolutionunits",
    "bag":"32-temporal-direct-42-resolutionbagunits",
    "independent":"32-independent-direct-42-resolutionunits",
}
RANGES = ((1,20),(21,40),(41,60),(21,200),(161,200),(201,400),(1,400))


def bands(z):
    n,c,t,h,w = z.shape
    if t%20:
        raise ValueError(t)
    at5 = z.unflatten(2,(t//5,5)).mean(3)
    at10 = at5.unflatten(2,(t//10,2)).mean(3)
    at20 = at10.unflatten(2,(t//20,2)).mean(3)
    dc = at20.mean(2,keepdim=True)
    return dict(constant=dc,window=at20-dc,ten=at10-at20.repeat_interleave(2,2),
                five=at5-at10.repeat_interleave(2,2),frame=z-at5.repeat_interleave(5,2))


def permute(value,band):
    if band=="window":
        return value.roll(1,2)
    if band=="constant":
        return value
    group = 5 if band=="frame" else 2
    return value.unflatten(2,(-1,group)).flip(3).flatten(2,3)


def power(z):
    return z.square().mean((1,2,3,4))


def contrast(err,delta):
    n = len(err)
    target,correction = bands(err),bands(delta)
    stats = {}
    for k,v in target.items():
        a = correction[k]
        moved = permute(a,k)
        stats[k] = torch.stack((power(v),power(v-a),power(v-moved),power(a)),1)
    summed = torch.stack(list(stats.values())).sum(0)
    torch.testing.assert_close(summed[:,0],power(err),rtol=1e-9,atol=1e-15)
    torch.testing.assert_close(summed[:,1],power(err-delta),rtol=1e-9,atol=1e-15)
    torch.testing.assert_close(summed[:,3],power(delta),rtol=1e-9,atol=1e-15)
    assert summed.shape==(n,4)
    return stats


@torch.inference_mode()
def measure():
    ds = Episodes("dipred","dev")
    models = {k:build(v) for k,v in MODELS.items()}
    ref = build("corrected")
    draw = IssuedDraw(ref.gain.path.native.native)
    ref.gain.path.native = draw
    rows = []
    for batch in groups(ds.cases(400,"dev"),2):
        seq = ds.load(batch,400)
        x,y = seq[:,:,:20].contiguous(),seq[:,:,20:]
        contexts = {k:m.net.prepare(x) for k,m in models.items()}
        shared = {k:[] for k in models}
        previous = x
        labels = []
        def read(_,args):
            labels.append(int(args[1][0]))
        def issued(t,h,p):
            nonlocal previous
            assert torch.equal(h,previous) and len(labels)==4*(t//20+1)
            previous = p
            for k,m in models.items():
                a,c = m.net(contexts[k],h,draw.field,t)
                shared[k].append(draw.field+a+c)
        hook = draw.native.net.net.register_forward_pre_hook(read)
        try:
            strong = ref(x,400,observe=issued)
        finally:
            hook.remove()
        assert labels==[99,66,33,0]*20
        predictions = {(k,"shared"):torch.cat(v,2) for k,v in shared.items()}
        predictions.update({(k,"rollout"):m(x,400) for k,m in models.items()})
        for (name,history),pred in predictions.items():
            for lo,hi in RANGES:
                target = (y[:,:,lo-1:hi].double()-strong[:,:,lo-1:hi].double())
                delta = (pred[:,:,lo-1:hi].double()-strong[:,:,lo-1:hi].double())
                base_total = power(target).tolist()
                for band,mat in contrast(target,delta).items():
                    for case,base,(old,new,shuffled,energy) in zip(batch,base_total,mat.cpu().tolist()):
                        rows.append(dict(arm=name,history=history,lo=lo,hi=hi,band=band,file=case["file"],
                                         condition=case["re"],origin=case["start"],base_total=base,
                                         base=old,mse=new,gain=old-new,permuted_gain=old-shuffled,power=energy))
    return pd.DataFrame(rows)


def summarize(d):
    keys = ["arm","history","lo","hi","band"]
    vals = ["base_total","base","mse","gain","permuted_gain","power"]
    re = d.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
    macro = re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
    s = pd.concat((re,macro)).reset_index()
    s["gain_pct"] = 100*s.gain/s.base_total
    s["permuted_pct"] = 100*s.permuted_gain/s.base_total
    s["base_fraction_pct"] = 100*s.base/s.base_total
    return s


if __name__=="__main__":
    configure("cuda")
    d = measure()
    d.to_csv(ROOT/"results/full_residual_resolution_effect_records.csv.gz",index=False)
    s = summarize(d)
    s.to_csv(ROOT/"results/full_residual_resolution_effect_summary.csv",index=False)
    print(s.query('condition=="equal_Re" and lo==21 and hi==200').pivot_table(
        index=["history","arm"],columns="band",values="gain_pct").round(4).to_string())
