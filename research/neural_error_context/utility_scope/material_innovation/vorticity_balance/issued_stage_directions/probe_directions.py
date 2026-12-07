"""Compare oracle room and legally recoverable signed effects at matched local rank."""
import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F

from acquire_poitiers import sha_file
from data_band import MatchedWindows
from episode_model import UNIT
from fit_episode import strategy
from fit_hidden import signed_rows
from fit_horizon_state import save_receipt
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_patch import clocks
from hidden_cache import HiddenArchive,RECORD,tensor_keys
from medium_matching import matched_ids
from regime_data import HISTORY
from ridge_data import FOLDS
from score_external import GZIP
from stage_geometry import SOURCES,build,coefficients,reconstruct,stitch
from train_prefix import configure

ROOT=Path(__file__).resolve().parent
READS=("motion","signed","absolute")
BOUND=.15


@torch.no_grad()
def pack(panel,ix,archive,point,proxy,**kwargs):
    x,r=clocks(panel,ix)
    refs=panel.data["refs"]
    clean,_=archive.lookup(x)
    return build(x,r,point(panel,ix),refs["native"][ix],refs[HISTORY][ix],clean,proxy,**kwargs)


def obs_features(packet):
    ep=packet.episode
    x=F.avg_pool3d(torch.cat((ep.current,packet.common),dim=1),(4,2,2)).permute(0,2,3,4,1)
    raw=F.avg_pool3d(ep.history_features,(1,2,2)).mean(dim=2)
    raw=raw[:,None].permute(0,1,3,4,2).expand(-1,5,-1,-1,-1)
    read={"motion":torch.cat((x,raw),dim=-1)}
    for name,v in (("signed",ep.outcomes),("absolute",ep.outcomes.abs())):
        pooled=F.avg_pool3d(v,(1,2,2)).flatten(1,2).permute(0,2,3,1)
        y=pooled[:,None].expand(-1,5,-1,-1,-1)
        read[name]=torch.cat((read["motion"],y.asinh()),dim=-1)
    return read


class Ridge:
    def __init__(self,values,target,weight):
        x=values.double().flatten(0,-2)
        y=target.double().flatten(0,-2)
        w=weight.double().flatten()[:,None]
        total=w.sum()
        assert total>0
        self.x0=(x*w).sum(0)/total
        self.y0=(y*w).sum(0)/total
        self.scale=(((x-self.x0).square()*w).sum(0)/total).sqrt().clamp_min(.02)
        z=(x-self.x0)/self.scale
        C=(z.mT@(z*w))/total
        T=(z.mT@((y-self.y0)*w))/total
        self.beta=torch.linalg.solve(C+.06*torch.eye(C.shape[0],device=C.device,dtype=C.dtype),T)

    def __call__(self,x):
        return (((x-self.x0)/self.scale)@self.beta+self.y0).to(x).clamp(-BOUND,BOUND)


def fit_all(values,target,files,rates):
    weight=target.new_tensor(1/files.map(files.value_counts()).to_numpy())[:,None,None,None]*values.mask
    features=obs_features(values)
    projections={k:coefficients(v,target) for k,v in values.banks.items()}
    result={}
    for n,x in features.items():
        for k,y in projections.items():
            for r in (1,2):
                ix=rates.eq(r)
                result[n,k,r]=Ridge(x[ix],y[ix],weight[ix])
    return result


def apply(result,fields,mask,rates,head,name):
    coef=fields.new_zeros((*mask.shape,3))
    for rate in (1,2):
        keep=rates==rate
        coef[keep]=result[head,name,rate](fields[keep])
    return coef*mask[...,None]


@torch.inference_mode()
def run(role):
    torch.backends.cuda.matmul.allow_tf32=False
    bank,archive=MatchedWindows(),HiddenArchive()
    out=ROOT/"probe"/role
    out.mkdir(exist_ok=True,parents=True)
    raw,utility,coverage=[],[],[]
    for f,_ in enumerate(FOLDS):
        a,b,held,matches,_,cut,*_=bank.fold(f)
        n=len(a.data["rows"])
        ix=matched_ids(matches,n)
        slots=[(a,ix["measured"]),(b,[j-n for j in ix["numerical"]])]
        slots=slots if role=="mixed" else slots[:1]
        anchor,proxy=strategy(role,f,42,cut)
        all_train=[pack(p,k,archive,anchor,proxy) for p,k in slots]
        training=stitch(*all_train) if role=="mixed" else all_train[0]
        target=torch.cat([p.data["y"][k] for p,k in slots])-training.anchor
        meta=pd.concat([p.data["rows"].iloc[k].assign(file=str(i)+":"+p.data["rows"].iloc[k].file)
                        for i,(p,k) in enumerate(slots)],ignore_index=True)
        rates=target.new_tensor(meta.rate.to_numpy())
        fit=fit_all(training,target,meta.file,rates)
        seen={q for p,k in slots for q in tensor_keys(p.data["x"][k])}
        for p in held:
            assert seen.isdisjoint(tensor_keys(p.data["x"]))
            x=pack(p,slice(None),archive,anchor,proxy)
            err=p.data["y"]-x.anchor
            r=err.new_tensor(p.data["rows"].rate.to_numpy())
            features=obs_features(x)
            records(raw,p,f,"stage_anchor",0,42,x.anchor.cpu())
            for name,basis in x.banks.items():
                directions={"oracle_"+name:coefficients(basis,err).clamp(-BOUND,BOUND)}
                directions.update({k+"_"+name:apply(fit,v,x.mask,r,k,name) for k,v in features.items()})
                for arm,coef in directions.items():
                    delta=reconstruct(basis,coef)
                    loss=(err-delta).square().mean((1,2,3,4))
                    base=err.square().mean((1,2,3,4))
                    energy=delta.square().mean((1,2,3,4))
                    two=2*(err*delta).mean((1,2,3,4))
                    torch.testing.assert_close(loss,base-two+energy,atol=2e-8,rtol=1e-5)
                    if arm.startswith("oracle"):
                        assert (loss<=base+1e-8).all()
                    point=x.anchor+delta
                    records(raw,p,f,arm,0,42,point.cpu())
                    signed_rows(utility,p,arm,role,f,42,0,point.cpu(),delta.cpu())
                    meta=p.data["rows"][["file","group","boundary","rate"]].to_dict("records")
                    mask=x.mask.float().mean((1,2,3))
                    for m,line in zip(meta,torch.stack((base,loss,two,energy,mask),dim=1).cpu().tolist()):
                        coverage.append(dict(**m,scope=p.scope,fold=f,arm=arm,base=line[0],mse=line[1],
                                             twice_alignment=line[2],energy=line[3],eligible_fraction=line[4]))
        print("matched rank, finite oracle and legal direction prediction",role,f,flush=True)
    table=with_columns(pd.DataFrame(raw))
    key=["scope","file","rate","boundary","arm","seed"]
    assert not table.duplicated(key+["lead"]).any() and table.groupby(key).lead.nunique().eq(20).all()
    table.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(utility).to_csv(out/"signed_utility.csv.gz",index=False,compression=GZIP)
    c=pd.DataFrame(coverage)
    c.to_csv(out/"full_window.csv",index=False)
    labels=["scope","rate","arm"]
    columns=["base","mse","twice_alignment","energy","eligible_fraction"]
    q=c.groupby([*labels,"file"])[columns].mean().groupby(level=labels).mean()
    q.assign(gain_pct=100*(1-q.mse/q.base)).to_csv(out/"summary.csv")
    save_receipt(out,"receipt.json",code=sha_file(__file__),adapter=sha_file(ROOT/"stage_geometry.py"),
                 source=bank.provenance,native=sha_file(RECORD/"receipt.json"),new_native_denoises=0,
                 new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role",choices=("mixed","measured"),default="mixed")
    a=parser.parse_args()
    configure()
    run(a.role)
