"""Fit matched real/numerical and Native/no-increment models to a shared frozen anchor."""
import argparse
import csv

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from ridge_data import DOMAINS, FOLDS, ROOT, SCALE, fold_arrays, load

RUNS = ROOT / "runs"
STEPS = (160,320)
SEEDS = (7,42,109)
ARMS = ("with_native", "without_native")
BATCH = 8
LR = 0.001
WIDTH = 16


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.enter = nn.Conv3d(16,WIDTH,3,padding=1)
        self.temporal = nn.Conv3d(WIDTH,WIDTH,3,padding=(2,1,1), dilation=(2,1,1))
        self.exit = nn.Conv3d(WIDTH,2,1)
        nn.init.zeros_(self.exit.weight)
        nn.init.zeros_(self.exit.bias)

    def forward(self, feature):
        x = F.silu(self.enter(feature))
        y = self.exit(x + F.silu(self.temporal(x)))
        b, c, t, _, _ = y.shape
        z = F.interpolate(y.transpose(1,2).flatten(0,1), size=(32,64),mode="bilinear",align_corners=False)
        return z.reshape(b,t,c,32,64).transpose(1,2)*SCALE


def inputs(z, arm):
    if arm == "with_native":
        return z
    assert arm == "without_native"
    return torch.cat((z[:,:-2],torch.zeros_like(z[:,-2:])),dim=1)


def schedule(train, seed):
    rng = np.random.default_rng(seed)
    return [rng.choice(train, BATCH, replace=False).tolist() for _ in range(max(STEPS))]


def fit_model(fit, order, domain, arm, seed, fold):
    path = RUNS / f"{domain}_{arm}_{seed}_{fold}"
    path.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(seed)
    model = Residual().cuda()
    opt = torch.optim.AdamW(model.parameters(),lr=LR,weight_decay=1e-4)
    x = inputs(fit.features,arm)
    order = torch.tensor(order,device=x.device)
    stats = []
    products = {}
    for step, pos in enumerate(order,1):
        output = model(x[pos])
        loss = ((fit.target[pos]-fit.center[pos]-output)/SCALE).square().mean()
        if step == 1:
            assert output.abs().max().item()==0
        opt.zero_grad(set_to_none=True)
        loss.backward()
        grad = nn.utils.clip_grad_norm_(model.parameters(),1)
        opt.step()
        if step in (1,2) or step%20==0:
            stats.append((step,loss.item(),grad.item(),output.square().mean().item()))
        if step in STEPS:
            weight = path / f"step{step}.pt"
            temporary = path / f"step{step}.part"
            torch.save(model.state_dict(),temporary)
            temporary.replace(weight)
            products[weight.name] = sha_file(weight)
    with (path/"train.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(("step","normalized_mse","gradient","correction_m_s2"))
        writer.writerows(stats)
    assert np.isfinite(stats).all() and stats[1][2] > 0
    products["train.csv"] = sha_file(path/"train.csv")
    write(path/"receipt.json",dict(products=products, train_code=sha_file(__file__),
                                  data=sha_file(ROOT/"data_identity.json"),parameters=sum(p.numel() for p in model.parameters()),
                                  updates=max(STEPS),schedule_sha256=sha_file(RUNS/f"schedule_{seed}_{fold}.json")))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=SEEDS,action="append")
    args = cli.parse_args()
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    panels = {k: v.to("cuda") for k,v in load().items()}
    for seed in args.seed or SEEDS:
        for fold,groups in enumerate(FOLDS):
            train, held = fold_arrays(panels["measured"].rows,groups)
            assert train and held
            order = schedule(train,seed)
            RUNS.mkdir(exist_ok=True)
            write(RUNS/f"schedule_{seed}_{fold}.json",order)
            for domain in DOMAINS:
                for arm in ARMS:
                    path = RUNS / f"{domain}_{arm}_{seed}_{fold}" / "receipt.json"
                    if not path.exists():
                        fit_model(panels[domain],order,domain,arm,seed,fold)
                        print(seed,fold,domain,arm,"complete",flush=True)


if __name__ == "__main__":
    main()
