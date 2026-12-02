"""Change only the interior ordering or interior spatial fluctuations of a measured prefix."""
import argparse

import pandas as pd
import torch

from .data import ROOT, Episodes
from .prefix_state import PrefixState, files
from .residual_change_data import cache_path


def interiors(x,partner,action):
    if action=="normal":
        return x
    inside=x[:,:,1:-1]
    if action=="reverse_interior":
        wave=inside.flip((2,))
    elif action=="other_origin_interior":
        other=inside[partner]
        wave=inside.mean(2,keepdim=True)+(other-other.mean(2,keepdim=True))
    else:
        raise ValueError(action)
    result=torch.cat((x[:,:,:1],wave,x[:,:,-1:]),2)
    assert torch.equal(result[:,:,0],x[:,:,0]) and torch.equal(result[:,:,-1],x[:,:,-1])
    assert torch.allclose(result.mean(2),x.mean(2),atol=2.e-6,rtol=1.e-5)
    return result


@torch.inference_mode()
def test(ds,seed,width):
    d=torch.load(cache_path(seed,"dev"),map_location="cpu")
    cs=ds.cases(200,"dev",seed)
    assert [(c["file"],c["start"],c["re"]) for c in cs]==[tuple(v) for v in d["config"]["episodes"]]
    pre=torch.stack([torch.from_numpy(ds.arrays[c["file"]][:,c["start"]:c["start"]+20]) for c in cs])
    partner=torch.arange(len(cs)).reshape(-1,2).flip((1,)).flatten()
    assert all(cs[i]["file"]==cs[k]["file"] and cs[i]["start"]!=cs[k]["start"] for i,k in enumerate(partner))
    rows=[]
    for arm in ("ordered","unordered"):
        net=PrefixState(width,arm)
        ck=torch.load(files(arm,seed,width)[0],map_location="cpu");net.load_state_dict(ck["model"]);net.eval()
        for action in ("normal","reverse_interior","other_origin_interior"):
            raw=interiors(pre,partner,action)
            z=net.encode(raw)
            for j in range(10):
                v=net(z,d["x"][:,j],torch.full((len(cs),),j))
                y=d["e"][:,j]
                gain=(2*v*y-v.square()).mean((1,2,3,4))
                wave=v-v.mean(2,keepdim=True)
                wg=(2*wave*y-wave.square()).mean((1,2,3,4))
                for c,g,wg_i,base in zip(cs,gain.tolist(),wg.tolist(),d["mse"][:,j].tolist()):
                    rows.append(dict(file=c["file"],origin=c["start"],condition=c["re"],arm=arm,action=action,
                                     t=j*20,gain=g,wave_gain=wg_i,base=base))
    df=pd.DataFrame(rows);sums=[]
    for (arm,action),g in df.groupby(["arm","action"]):
        for lo,hi in ((1,20),(21,40),(21,200),(161,200)):
            tab=g[(g.t>=lo-1)&(g.t<hi)].groupby(["condition","file"])[["gain","wave_gain","base"]].mean().groupby(level=0).mean()
            for cond,v in [("equal_Re",tab.mean()),*tab.iterrows()]:
                sums.append(dict(arm=arm,action=action,condition=cond,lo=lo,hi=hi,gain_pct=100*v.gain/v.base,
                                 wave_pp=100*v.wave_gain/v.base))
    sf=pd.DataFrame(sums)
    keys=["arm","condition","lo","hi"]
    s=sf.merge(sf[sf.action=="normal"][keys+["gain_pct"]],on=keys,suffixes=("","_correct"),validate="many_to_one")
    s["correct_order_pp"]=s.gain_pct_correct-s.gain_pct
    stem=ROOT/"results"/f"prefix_state_order_w{width}_{seed}"
    df.to_csv(str(stem)+".csv.gz",index=False);s.to_csv(str(stem)+"_summary.csv",index=False)
    invariant=s.query('arm=="unordered" and action=="reverse_interior"')
    assert invariant.correct_order_pp.abs().max()<1.e-4


if __name__=="__main__":
    torch.set_num_threads(2);p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7]);p.add_argument("--width",type=int,default=12)
    a=p.parse_args();ds=Episodes("dipred","dev")
    for seed in a.seeds:test(ds,seed,a.width)
