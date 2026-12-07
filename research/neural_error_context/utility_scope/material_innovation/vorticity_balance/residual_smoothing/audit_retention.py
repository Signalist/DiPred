"""Locate the effective state history and measure step resets with fixed weights."""
from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from fit_smoother import LOCK,OUT as FIT,ROOT,STEPS,load
from ridge_data import FOLDS,fold_arrays
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from smoother_model import Smoother
from train_prefix import configure

OUT=ROOT/"retention"


@torch.no_grad()
def audit(m,q,s,base,target):
    signals={}
    hook1=m.initialize.register_forward_hook(lambda _,a,b:signals.update(initial=b.tanh()))
    hook2=m.evidence.register_forward_hook(lambda _,a,b:signals.update(evidence=b))
    default,state=m(q,s,"bidirectional")
    hook1.remove()
    hook2.remove()
    k,v=signals["evidence"].chunk(2,dim=1)
    g=.1+.8*k.sigmoid()
    v=v.tanh()
    a,b=signals["initial"].chunk(2,dim=1)
    reset=torch.cat((g*a+(1-g)*v,(1-g)*b+g*v),dim=1)
    hook=m.current.register_forward_pre_hook(lambda _,a:(reset,))
    frozen,_=m(q,s,"bidirectional")
    hook.remove()
    carry=[]
    for lag in (1,4,8):
        carry.extend([g.unfold(2,lag,1).prod(dim=-1).mean((1,2,3,4)),
                      (1-g).unfold(2,lag,1).prod(dim=-1).mean((1,2,3,4))])
    e=target.double()-base.double()
    delta=default.double()
    e_dyn=e-e.mean(2,keepdim=True)
    axes=(1,2,3,4)
    stat=(e.square().mean(axes),(e-delta).square().mean(axes),
          (e-frozen).square().mean(axes),e_dyn.square().mean(axes),(e_dyn-delta).square().mean(axes),
          (e_dyn-frozen).square().mean(axes),(2*e_dyn*delta).mean(axes),delta.square().mean(axes),
          state.var(dim=axes),*carry)
    assert torch.allclose(stat[0]-stat[1],stat[6]-stat[7],rtol=1e-4,atol=2e-11)
    return torch.stack(stat,dim=1).cpu().tolist()


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    panels,_=load()
    all_scores=[]
    names=("base","bidirectional","reset","base_dynamic","bidirectional_dynamic","reset_dynamic","alignment","energy",
           "state_var","causal_lag1","reverse_lag1","causal_lag4","reverse_lag4","causal_lag8","reverse_lag8")
    for fold,g in enumerate(FOLDS):
        folder=FIT/"mixed"/f"{fold}_42_bidirectional"
        receipt=read_json(folder/"receipt.json")
        path=folder/f"step{STEPS[-1]}.pt"
        assert receipt["lock"]==sha_file(LOCK) and receipt["products"][path.name]==sha_file(path)
        m=Smoother().cuda().eval()
        m.load_state_dict(torch.load(path,map_location="cuda",weights_only=True))
        for domain,p in panels.items():
            _,ids=fold_arrays(p.rows,g)
            for j in range(0,len(ids),4):
                z=ids[j:j+4]
                scores=audit(m,p.inp[0][z],p.inp[2][z],p.base[z],p.target[z])
                for i,score in zip(z,scores):
                    raw=p.rows[i]
                    attrs={k:raw[k] for k in ("file","group","origin","rate")}
                    all_scores.append(dict(domain=domain,fold=fold,**attrs,**dict(zip(names,score))))
    result=pd.DataFrame(all_scores)
    assert len(result)==128
    result.to_csv(OUT/"windows.csv",index=False)
    pairs=[]
    for (dom,rate),r in pd.concat((result,result.assign(rate=0))).groupby(["domain","rate"]):
        block=r.groupby(["group","file"])[list(names)].mean()
        for which,against in (("bidirectional","base"),("bidirectional","reset"),("bidirectional_dynamic","base_dynamic"),
                              ("bidirectional_dynamic","reset_dynamic"),("reset_dynamic","base_dynamic")):
            pairs.append(dict(domain=dom,rate=rate,arm=which,ref=against,**boot(block[[which,against]],gain),
                              **{k:block[k].mean() for k in names[9:]}))
    p=pd.DataFrame(pairs)
    p.to_csv(OUT/"paired.csv",index=False)
    write(OUT/"receipt.json",dict(code=sha_file(Path(__file__)),fits=sha_file(FIT/"mixed"/"receipt.json"),rows=len(result),
          new_denoises=0,future_targets_for_score_only=True,products={k.name:sha_file(k) for k in OUT.glob("*.csv")}))
    print(p.query("rate==0").to_string(index=False),flush=True)


if __name__=="__main__":
    main()
