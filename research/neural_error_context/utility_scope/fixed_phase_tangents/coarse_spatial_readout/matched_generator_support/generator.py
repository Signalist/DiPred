"""Train and replay variable-prefix causal auxiliaries on shared real target tasks."""

from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn

from fit_phase import save, trusted


CUTS = (8, 12)
MODES = ("latest", "mean")
SHORT = 4
LONG = 20


class PrefixForecast(nn.Module):
    def __init__(self, anchor, width=20):
        super().__init__()
        if anchor not in MODES:
            raise ValueError(f"Unknown auxiliary reference {anchor}")
        self.anchor = anchor
        self.encoder = nn.Sequential(nn.Conv2d(19, width, 3, padding=1), nn.SiLU(),
                                     nn.Conv2d(width, width, 3, padding=1), nn.SiLU())
        self.output = nn.Conv2d(width, 2*LONG, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, prefix, dt, horizon):
        if not 6 <= prefix.shape[2] <= LONG or not 1 <= horizon <= LONG:
            raise ValueError("Invalid causal prefix or forecast horizon")
        last = prefix[:, :, -1:]
        mean = prefix.mean(2, keepdim=True)
        std = (prefix-mean).square().mean((1,2,3,4),keepdim=True).sqrt().clamp_min(.002)
        recent = ((prefix[:, :, -6:]-last)/std).flatten(1,2)
        background = (mean-last).squeeze(2)/std.squeeze(2)
        point = last.squeeze(2)/prefix.square().mean((1,2,3,4),keepdim=True).sqrt().squeeze(2).clamp_min(.005)
        envelope = (prefix-last).square().mean(2).sqrt()/std.squeeze(2)
        interval = dt[:,None,None,None].expand(-1,1,*last.shape[-2:])/.04
        features = torch.cat((recent,background,point,envelope,interval),1).asinh()
        future = self.output(self.encoder(features)).unflatten(1, (2,LONG))[:, :, :horizon]
        base = last if self.anchor == "latest" else mean
        return base + future*std


def draw(records, steps, seed):
    rng = np.random.default_rng(seed)
    by_file = [part.index.to_numpy() for _,part in records.groupby("file")]
    assert all(len(f)>0 for f in by_file)
    return [np.asarray([rng.choice(by_file[j]) for j in rng.integers(len(by_file),size=4)])
            for _ in range(steps)]


def fit(mode, fields, target, dt, draw_ids, folder, seed, groups):
    torch.manual_seed(seed)
    device=fields.device
    net=PrefixForecast(mode).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.002)
    scale=float((target-fields[:, :, -1:]).square().mean())
    training=[]
    start=perf_counter()
    for step,chosen in enumerate(draw_ids,1):
        ix=torch.as_tensor(chosen,device=device)
        x, y, stride=fields[ix], target[ix], dt[ix]
        long=net(x,stride,LONG)
        if step==1:
            base=x[:, :, -1:] if mode=="latest" else x.mean(2,keepdim=True)
            torch.testing.assert_close(long,base.expand_as(long),atol=0,rtol=0)
        long_loss=(long-y).square().mean()
        short_losses=[(net(x[:, :, :cut],stride,SHORT)-x[:, :, cut:cut+SHORT]).square().mean() for cut in CUTS]
        short_loss=torch.stack(short_losses).mean()
        loss=(.75*long_loss+.25*short_loss)/scale
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        n=torch.stack([p.grad.square().sum() for p in net.parameters()]).sum().sqrt()
        assert torch.isfinite(n)
        if step==2:
            assert net.encoder[0].weight.grad.abs().sum()>0
        optimizer.step()
        training.append((step,long_loss.item(),short_loss.item(),n.item()))
    folder.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(training,columns=["update","long_mse","short_mse","gradient"]).to_csv(folder/"train.csv",index=False)
    pd.DataFrame(draw_ids).to_csv(folder/"draws.csv",index=False,header=False)
    torch.save(net.state_dict(),folder/"weights.pt")
    save(folder,seconds=perf_counter()-start,groups=list(map(int,groups)),windows=len(fields),updates=len(draw_ids),
         params=sum(p.numel() for p in net.parameters()),seed=seed)
    return net.eval()


def load(folder, mode, device="cuda"):
    trusted(folder,"weights.pt")
    net=PrefixForecast(mode).to(device)
    net.load_state_dict(torch.load(folder/"weights.pt",map_location="cpu",weights_only=True))
    return net.eval()


@torch.inference_mode()
def issue(net, fields, dt):
    full=[]; back=[]
    for x,stride in zip(fields.split(12),dt.split(12)):
        f=net(x,stride,LONG)
        obs=[]
        for cut in CUTS:
            prefix=x[:, :, :cut].contiguous()
            issued=net(prefix,stride,SHORT)
            if len(full)==0:
                torch.testing.assert_close(issued,net(prefix,stride,LONG)[:, :, :SHORT],atol=0,rtol=0)
            obs.append(issued.clone())
        full.append(f.clone())
        back.append(torch.stack(obs,1))
    # Leave inference mode so archived fields also work as frozen operands in a trainable corrector.
    with torch.inference_mode(False):
        return torch.cat(full).clone(), torch.cat(back).clone()
