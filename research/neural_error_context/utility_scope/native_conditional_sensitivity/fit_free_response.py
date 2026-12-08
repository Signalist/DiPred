"""Learn arbitrary dynamic vector corrections from matched response features."""

from native_jvp import RESPONSES

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from audit_coverage import write
from cache_sensitivity import HERE, roster
from dynamic_corrector import RECEIVER_PATH, package
from fit_dynamic import setup
from fit_local_response import summarize
from fit_phase import GZIP, output_rows, save, trusted
from kinematics_data import digest
from phase_regime_data import order, pool
from score_sensitivity import REFERENCES, match

STAGES = (120,240)
OUT = HERE/"free_42_240"


class VectorCorrector(nn.Module):
    def __init__(self,channels):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv3d(channels,16,3,padding=1),nn.SiLU(),
                                    nn.Conv3d(16,16,3,padding=1),nn.SiLU())
        self.head = nn.Conv3d(16,8,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,x,scale,size):
        v = self.layers(x)
        w = self.head(v)
        n,c,t,h,k = w.shape
        px = F.pixel_shuffle(w.transpose(1,2).reshape(n*t,c,h,k),2)
        field = F.interpolate(px,size=size,mode="bilinear",align_corners=False)
        d = field.reshape(n,t,2,*size).transpose(1,2)*scale
        return d-d.mean(2,keepdim=True),v


def features(pack,action):
    d = pool(action)/pack.scale
    amp = (d.square().mean(1,keepdim=True)+1e-12).sqrt()
    return torch.cat((pack.issued,pack.support.square().mean(2,keepdim=True).sqrt().expand(
                       -1,-1,20,-1,-1),d.asinh(),amp.asinh()),dim=1)


def train(folder,x,pack,truth,weights,draws,stamp):
    if (folder/"receipt.json").is_file() and all((folder/f"step{s}.pt").is_file() for s in STAGES):
        assert trusted(folder,"train.csv")["definition"]==stamp
        return
    folder.mkdir(exist_ok=True)
    torch.manual_seed(42)
    m = VectorCorrector(x.shape[1]).cuda()
    opt = torch.optim.AdamW(m.parameters(),lr=.0008,weight_decay=.001)
    start = perf_counter()
    seen = []
    for step,index in enumerate(draws,1):
        i = torch.as_tensor(index,device=x.device)
        d,z = m(x[i],pack.scale[i],pack.base.shape[-2:])
        p = pack.base[i]+d
        error = (p-truth[i]).square().mean((1,3,4))
        loss = (error.mean(1)/weights[i]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        size = torch.nn.utils.clip_grad_norm_(m.parameters(),.8)
        h = m.head.weight.grad.norm()
        s = m.layers[0].weight.grad.norm()
        if step==1:
            assert torch.equal(pack.base[i],p) and h>0
        if step==2:
            assert s>0
        opt.step()
        alignment = (2*d*(truth[i]-pack.base[i])).mean()
        values = (loss,error.mean(),error[:,0].mean(),error[:,-5:].mean(),d.square().mean(),
                  alignment,z.var(unbiased=False),size,h,s)
        seen.append((step,perf_counter()-start,*torch.stack(values).detach().cpu().tolist()))
        if step in STAGES:
            torch.save(m.state_dict(),folder/f"step{step}.pt")
    table = pd.DataFrame(seen,columns=("step","seconds","objective","mse","first","last5","action_energy",
                                             "twice_alignment","state_var","gradient","head_grad","stem_grad"))
    assert np.isfinite(table.to_numpy()).all()
    table.to_csv(folder/"train.csv",index=False)
    save(folder,definition=stamp,updates=len(draws),trainable_parameters=sum(p.numel() for p in m.parameters()),
         presentations=draws.size,new_native_denoises=0)


@torch.inference_mode()
def predict(folder,s,x,pack):
    key = f"step{s}.pt"
    trusted(folder,key)
    model = VectorCorrector(x.shape[1]).cuda()
    model.load_state_dict(torch.load(folder/key,map_location="cpu",weights_only=True))
    model.eval()
    output = []
    for idx in torch.arange(len(x),device=x.device).split(8):
        d,_ = model(x[idx],pack.scale[idx],pack.base.shape[-2:])
        output.append((pack.base[idx]+d).cpu())
    result = torch.cat(output)
    torch.testing.assert_close(result.mean(2),pack.base.cpu().mean(2),atol=1e-7,rtol=2e-5)
    return result


def run():
    OUT.mkdir(exist_ok=True)
    full = HERE/"full"
    cfg = trusted(full,"response.pt")
    data = torch.load(full/"response.pt",map_location="cpu",weights_only=True)
    groups,fixed,identity = roster("full")
    rows_match = pd.read_csv(full/"inputs.csv.gz")
    assert rows_match.input_sha256.tolist()==[s for rows,_ in groups for s in rows.input_sha256]
    actual = [package(rows,{k:v for k,v in values.items() if k!="y"},fixed["anchor"]) for rows,values in groups]
    draws = order(groups[0][0],STAGES[-1],42)
    pd.DataFrame(draws).stack().reset_index(name="source_index").to_csv(OUT/"draws.csv.gz",index=False,compression=GZIP)
    source = OUT/"definition.json"
    write(source,dict(data=identity,cache=digest(full/"receipt.json"),receiver=digest(RECEIVER_PATH/"receipt.json"),
                     seed=42,budget=STAGES,definition=digest(HERE/"FREE_RESPONSE.md"),code=digest(Path(__file__))))
    curves,measure = [],{}
    for (rows,fields),p in zip(groups[1:],actual[1:]):
        b,y = p.base.cpu(),fields["y"]
        for name in (*REFERENCES,"frozen_receiver"):
            output_rows(curves,rows,name,0,42,b if name=="frozen_receiver" else fields[name],y,b)
    for arm in RESPONSES:
        cursor = 0
        for (rows,v),p in zip(groups,actual):
            part = slice(cursor,cursor+len(rows))
            d = match({"signed":data["signed"][part],arm:data[arm][part]})[arm].cuda().float()
            x = features(p,d)
            if cursor==0:
                y = v["y"].cuda()
                scales = y.new_tensor([fixed["fixed_risk"][domain] for domain in rows.domain])
                train(OUT/arm,x,p,y,scales,draws,digest(source))
                measure[arm] = digest(OUT/arm/"receipt.json")
                print(f"{arm}: {STAGES[-1]} vector correction updates",flush=True)
            else:
                for s in STAGES:
                    output_rows(curves,rows,arm,s,42,predict(OUT/arm,s,x,p),v["y"],p.base.cpu())
            cursor += len(rows)
    assert cursor==cfg["actual_inputs"]
    pd.DataFrame(curves).to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    save(OUT,definition=digest(source),fits=measure,new_native_denoises=0,new_confirmation_opened=0)
    summarize([OUT],HERE/"free_scores")


if __name__=="__main__":
    setup()
    run()
