import sys
import time
import numpy as np
import pandas as pd
import torch
from .core import CFG,OUT,Encoder,gram,solve,descriptor,data,configure,write_json,digest

@torch.no_grad()
def validate(net,pool,unit):
    losses=[]
    for _,x,y in pool:
        ph=net(x);g,c=gram(ph,y/unit)
        heads=[net.w0]
        for j in range(1,len(x)):
            sl=slice(max(0,j-4),j)
            heads.append(solve(g[sl].mean(0),c[sl].mean(0),net.w0,CFG["ridge"]))
        losses.append(float((ph@torch.stack(heads)*unit-y).square().mean()))
    return np.mean(losses)

def run(back):
    tr,val=data(back,"fit"),data(back,"val")
    unit=float((sum(y.square().sum() for _,_,y in tr)/sum(y.numel() for _,_,y in tr)).sqrt())
    desc=torch.cat([descriptor(x) for _,x,_ in tr])
    torch.save(dict(unit=unit,sd=desc.std(0).clamp_min(1e-5).cpu()),OUT/f"scale-{back}.pt")
    for seed in CFG["seeds"]:
        for kind in ("B","C"):
            rng=np.random.default_rng(seed);torch.manual_seed(seed)
            model=Encoder().cuda();opt=torch.optim.Adam(model.parameters(),lr=CFG["lr"])
            best=float("inf");history=[];start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
            for step in range(1,CFG["steps"]+1):
                xs=[];ys=[];masks=[]
                for file in rng.integers(len(tr),size=CFG["batch_episodes"]):
                    _,x,y=tr[file];q=int(rng.integers(len(x)))
                    idx=np.arange(q-4,q+1)
                    xs.append(x[idx.clip(0)]);ys.append(y[idx.clip(0)])
                    masks.append(idx[:-1]>=0)
                x=torch.stack(xs);y=torch.stack(ys)/unit
                mask=x.new_tensor(np.stack(masks))[:,:,None,None]
                phi=model(x);s=phi[:,:-1];target=y[:,:-1]
                g,c=gram(s,target)
                count=mask.sum(1).clamp_min(1)
                w=solve((g*mask).sum(1)/count,(c*mask).sum(1)/count,model.w0,CFG["ridge"]) if kind=="C" else model.w0
                query=(phi[:,-1]@w-y[:,-1]).square().mean()
                aux=(((s@model.w0-target).square()*mask).sum(1)/count).mean()
                loss=query+.25*aux
                opt.zero_grad();loss.backward();opt.step()
                v=None
                if step%CFG["validate_every"]==0 or step==1:
                    v=validate(model,val,unit)
                    if v<best:
                        best=v
                        torch.save(dict(state=model.state_dict(),unit=unit,step=step,val=v),OUT/f"{back}-{kind}-{seed}.pt")
                    print(back,kind,seed,step,v,flush=True)
                history.append(dict(step=step,train_query_mse=float(query)*unit**2,
                    train_aux_mse=float(aux)*unit**2,val=v,seconds=time.perf_counter()-start,
                    peak_bytes=torch.cuda.max_memory_allocated()))
            pd.DataFrame(history).to_csv(OUT/f"train-{back}-{kind}-{seed}.csv",index=False)
    write_json(OUT/f"lock-{back}.json",{p.name:digest(p) for p in sorted(OUT.glob(f"{back}-*.pt"))+ [OUT/f"scale-{back}.pt"]})

if __name__=="__main__":
    configure();run(sys.argv[1])
