"""Fit direct neural references on current source files without held-score selection."""
import csv

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file,write
from coverage_data import Banks,Orders,PLAN,ROOT,SEED
from ridge_data import SCALE
from run_innovations import read_json
from train_prefix import configure

OUT=ROOT/"anchor"
STEPS=(450,900)
MODES=("native_direct","history_direct")

class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        self.history=nn.Sequential(nn.Conv2d(40,24,3,padding=1),nn.SiLU(),nn.Conv2d(24,24,3,padding=1),nn.SiLU())
        self.query=nn.Conv3d(8,24,3,padding=1)
        self.combine=nn.Conv3d(48,24,3,padding=1)
        self.local=nn.Conv3d(24,20,(1,3,3),padding=(0,1,1))
        self.head=nn.Conv3d(20,8,1)
        self.keep=nn.Conv3d(20,2,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        nn.init.zeros_(self.keep.weight)
        nn.init.zeros_(self.keep.bias)

    def forward(self,x,point,rate):
        last=x[:,:,-1:]
        pool=lambda t:F.avg_pool3d(t,(1,2,2))
        z=F.avg_pool2d(x.flatten(1,2),2)
        h=self.history((z/SCALE).asinh())
        echo=point-last
        inc=torch.diff(torch.cat((last,point),2),dim=2)
        trend=(last-x[:,:,-5:-4]).expand_as(point)
        t=torch.arange(1,21,device=x.device,dtype=x.dtype)[None,None,:,None,None]/20
        dt=rate[:,None,None,None,None].to(x)
        time=torch.cat(((t*dt).expand(len(x),1,20,16,32),dt.expand(len(x),1,20,16,32)/2),1)
        raw=torch.cat(((pool(torch.cat((echo,inc,trend),1))/SCALE).asinh(),time),1)
        q=F.silu(self.query(raw))
        a=torch.cat((q,h[:,:,None].expand_as(q)),1)
        j=F.silu(self.local(q+F.silu(self.combine(a))))
        d=self.head(j).transpose(1,2).reshape(len(x)*20,8,16,32)
        d=F.pixel_shuffle(d,2).reshape(len(x),20,2,32,64).transpose(1,2)
        factor=F.interpolate(self.keep(j).tanh(),size=(20,32,64),mode="trilinear",align_corners=False)
        return point+factor*echo+SCALE*d


def tensors(bank,index,arm):
    r,data,refs=bank
    x=data["x"][index].cuda()
    b=refs["native"][index].cuda() if arm=="native_direct" else x[:,:,-1:].expand_as(x)
    speed=torch.as_tensor(r.iloc[index].rate.to_numpy(),device=x.device)
    return x,b,speed


def train(banks,arm,order):
    files=OUT/f"{arm}.json"
    if files.exists():
        proof=read_json(files)
        assert proof["groups"]==sha_file(PLAN) and proof["code"]==sha_file(__file__)
        assert all(sha_file(OUT/k)==v for k,v in proof["weights"].items())
        return
    torch.manual_seed(SEED)
    model=Direct().cuda()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    p=banks.panels["train"]
    log=[]
    states={}
    for i,ids in enumerate(order,1):
        x,b,r=tensors(p,ids,arm)
        y=p[1]["y"][ids].cuda()
        prediction=model(x,b,r)
        if i==1:
            assert torch.equal(prediction,b)
        loss=((prediction-y)/SCALE).square()
        optimizer.zero_grad(set_to_none=True)
        loss.mean().backward()
        g=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        if i==2:
            assert model.history[0].weight.grad.norm()>0
        opt=(i,loss.mean(),loss[:,:,:1].mean(),loss[:,:,-5:].mean(),g)
        log.append(tuple(float(x) for x in opt))
        optimizer.step()
        if i in STEPS:
            key=f"{arm}_{i}.pt"
            torch.save(model.state_dict(),OUT/key)
            states[key]=sha_file(OUT/key)
    f=OUT/f"{arm}_training.csv"
    with f.open("w") as q:
        w=csv.writer(q)
        w.writerow(("step","mse_scaled","first_scaled","late_scaled","gradient"))
        w.writerows(log)
    write(files,dict(arm=arm,parameters=sum(v.numel() for v in model.parameters()),groups=sha_file(PLAN),code=sha_file(__file__),
                     weights=states,training=sha_file(f),updates=len(order),held_labels_used_for_fit=False))
    print(arm,"completed",len(order),"updates",flush=True)


def load(arm,step=STEPS[-1]):
    p=OUT/f"{arm}_{step}.pt"
    assert read_json(OUT/f"{arm}.json")["weights"][p.name]==sha_file(p)
    m=Direct().cuda().eval()
    m.load_state_dict(torch.load(p,map_location="cuda",weights_only=True))
    return m


@torch.no_grad()
def issue(bank,arm):
    m=load(arm)
    pred=[]
    for start in range(0,len(bank[0]),8):
        ix=list(range(start,min(start+8,len(bank[0]))))
        pred.append(m(*tensors(bank,ix,arm)).cpu())
    return torch.cat(pred)


def main():
    configure()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    b=Banks()
    train_rows=b.panels["train"][0]
    schedule=Orders(train_rows,b,"broad",SEED)
    order=[schedule.draw() for _ in range(STEPS[-1])]
    pd.DataFrame(order).to_csv(OUT/"train_order.csv",index=False)
    for key in MODES:
        train(b,key,order)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),groups=sha_file(PLAN),order=sha_file(OUT/"train_order.csv"),
          models={k:sha_file(OUT/f"{k}.json") for k in MODES},updates=2*STEPS[-1],new_native_denoises=0))


if __name__=="__main__":
    main()
