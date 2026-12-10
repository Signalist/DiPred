"""Test lagged covariance transfer wholly inside real observed frames."""

from pathlib import Path

import pandas as pd
import torch

from acquire_poitiers import sha_file,write
from cross_covariance import local_average,products
from episode_data import Support
from local_context_operator import SCALE,observed_features,pool
from measured_replay import observations
from score_coverage import compare
from score_grouped import grouped_bounds
from train_prefix import configure

ROOT = Path(__file__).resolve().parent
OUT = ROOT/"prequential_covariance"
NAMES = ("aligned","reflected","spectrum","motion","persistence")


def square_root(a):
    penalty = .025*a.diagonal(dim1=-2,dim2=-1).mean(-1) + 5e-5
    a = a + torch.diag_embed(penalty.unsqueeze(-1).expand(*penalty.shape,2))
    values,u = torch.linalg.eigh(a)
    assert values.min()>0
    return (u*values.sqrt().unsqueeze(-2))@u.transpose(-1,-2)


def fit(e):
    n,c,t,h,w = e.shape
    assert t==8
    cuts = e.reshape(n,c,2,4,h,w)
    left = cuts[:,:,:,:-1].flatten(2,3)
    right = cuts[:,:,:,1:].flatten(2,3)
    a,b = (local_average(z.mean(dim=2)).permute(0,2,3,1).unsqueeze(-1) for z in (left,right))
    x,y = (square_root(products(z,z)-m@m.transpose(-1,-2)) for z,m in ((left,a),(right,b)))
    cross = products(left,right)-a@b.transpose(-1,-2)
    whiten = torch.linalg.solve(x, cross)@torch.linalg.inv(y)
    return a,b,x,y,whiten


@torch.no_grad()
def walk(error,movement):
    early = error[:,:,:8].double()
    motion = movement.double()
    motion = motion * (early.square().mean(dim=2,keepdim=True).sqrt()/
                       motion.square().mean(dim=2,keepdim=True).sqrt().clamp_min(1e-8))
    a,b,x,y,w = fit(early)
    _,_,_,_,alt = fit(motion)
    redir = torch.linalg.svdvals(w)
    u,_,v = torch.linalg.svd(alt,full_matrices=False)
    flip = w.new_tensor([[1,-1],[-1,1]])
    choices = (w,w*flip,torch.diag_embed(redir),(u*redir.unsqueeze(-2))@v)
    for z in choices:
        torch.testing.assert_close(torch.linalg.svdvals(z),redir,rtol=1e-10,atol=1e-10)
    actual = error[:,:,9:12].double()*SCALE
    initial = error[:,:,8].double().permute(0,2,3,1).unsqueeze(-1)
    guesses = []
    for matrix in choices:
        proposal = initial
        series = []
        for _ in range(3):
            rhs = torch.linalg.solve(x, proposal-a)
            proposal = b+y@matrix.transpose(-1,-2)@rhs
            series.append(proposal.squeeze(-1).permute(0,3,1,2))
        guesses.append(torch.stack(series,dim=2)*SCALE)
    guesses.append(initial.squeeze(-1).permute(0,3,1,2).unsqueeze(2).expand_as(actual)*SCALE)
    return [(z-actual).square().mean(dim=(1,3,4)).tolist() for z in guesses]


def run():
    configure()
    panels,record=observations()
    helper = Support()
    rows=[]
    for scope,p in panels.items():
        context = p["x"].cuda().contiguous()
        err = torch.cat([observed_features(x,helper)[1] for x in context.split(8)])
        guide = pool(torch.cat([context[:,:,t:t+4]-context[:,:,t-1:t+3] for t in (8,12)],dim=2))/SCALE
        error = walk(err,guide)
        for arm,values in zip(NAMES,error):
            for r,seq in zip(p["rows"].to_dict("records"),values):
                rows.extend(dict(scope=scope,arm=arm,file=r["file"],group=r["group"],boundary=r["boundary"],
                                 rate=r["rate"],lead=i,mse=m) for i,m in enumerate(seq,1))
    OUT.mkdir(exist_ok=True)
    files = (OUT/"observed_leads.csv",OUT/"paired.csv")
    raw = pd.DataFrame(rows)
    assert raw.groupby(["scope","arm","file","boundary","rate"]).lead.nunique().eq(3).all()
    raw.to_csv(files[0],index=False)
    result=[]
    for scope,group in raw.groupby("scope"):
        grouped = group.assign(label=group.arm,clock=group.rate,domain=scope).groupby(
            ["domain","group","file","clock","label"],as_index=False).mse.mean()
        for b in NAMES[1:]:
            bounds, n = grouped_bounds(grouped,"mse","aligned",b)
            for r in compare(grouped,"mse","aligned",b):
                if r["domain"]!="macro":
                    rate = r["rate"]
                    result.append(dict(arm="aligned",reference=b,groups=n,group_lo=bounds[0,rate],
                                       group_hi=bounds[1,rate],**r))
    report = pd.DataFrame(result)
    report.to_csv(files[1],index=False)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),protocol=sha_file(ROOT/"PREQUENTIAL_PROTOCOL.md"),
          data=record,new_native_denoises=0,new_confirmation_opened=0,future_labels_read=0,
          products={p.name:sha_file(p) for p in files}))
    print(report.query("rate==0")[["domain","reference","effect_pct","file_lo","file_hi","group_lo","group_hi"]]
          .round(5).to_string(index=False))


if __name__=="__main__":
    run()
