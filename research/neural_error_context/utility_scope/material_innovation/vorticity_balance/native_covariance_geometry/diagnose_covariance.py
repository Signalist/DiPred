"""Measure native joint sample geometry and held lead-block reconstruction."""
from types import SimpleNamespace

import pandas as pd
import torch
import torch.nn.functional as F

from acquire import fingerprint
from acquire_poitiers import sha_file,write
from issue_draws import ROOT,SAMPLES,cache
from observed_attention import rows as physical_rows
from run_innovations import read_json
from sampling_context.score_context import boot,gain
from score_external import GZIP
from spectral_phase_data import load as panels

OUT=ROOT/"diagnosis"
RANK=2
ARMS=("aligned","frame_scrambled","space_shift","history")


def settled(a):
    return a-a.mean(-3,keepdim=True)


def col(a):
    # N×draw×component×lead×height×width to N×height×width×draw×(component lead).
    return a.permute(0,4,5,1,2,3).flatten(-2,-1)


def projector(a):
    _,s,v=torch.linalg.svd(col(settled(a)).double(),full_matrices=False)
    assert s[...,:RANK].min()>0
    return v[...,:RANK,:],s


def back(a):
    return a.unflatten(-1,(2,20)).permute(0,3,4,1,2)


def coarse(x):
    return F.avg_pool2d(x.flatten(1,2),4).unflatten(1,(2,20))


def spatial(a):
    return a.repeat_interleave(4,-1).repeat_interleave(4,-2)


def shuffle_frames(raw):
    # Shuffling samples jointly across components preserves each observed frame's marginal exactly.
    g=torch.Generator().manual_seed(28014)
    src=raw.unbind(3)
    out=torch.stack([a[:,torch.randperm(SAMPLES,generator=g),:,:,:] for a in src],3)
    assert torch.equal(out.sort(dim=1).values,raw.sort(dim=1).values)
    return out


def oracle(v,coarse_error):
    e=col(coarse_error[:,None]).transpose(-2,-1).to(v)
    return spatial(back((v.transpose(-2,-1)@(v@e)).squeeze(-1))).float().cpu()


def conditioned(draws,target):
    a=draws.double()-draws.double().mean(dim=1,keepdim=True)
    e=coarse(target).double()
    # Provide the first five true residual frames only in this offline calculation.
    # Subtract the mean of just those provided error frames from both parts.
    prefix=e[:,:,:5]
    observed_mean=prefix.mean(2,keepdim=True)
    start=col((prefix-observed_mean)[:,None]).transpose(-2,-1)
    avg=a[:,:,:,:5].mean(dim=3,keepdim=True)
    front=col(a[:,:,:,:5]-avg)
    after=col(a[:,:,:,5:]-avg)
    marginal=front@front.transpose(-2,-1)
    scale=marginal.diagonal(dim1=-2,dim2=-1).mean(-1)[...,None,None].clamp_min(1e-10)
    w=torch.linalg.solve(marginal+.5*scale*torch.eye(len(front[0,0,0]),device=e.device,dtype=e.dtype),front@start)
    res=(after.transpose(-2,-1)@w).squeeze(-1)
    out=res.unflatten(-1,(2,15)).permute(0,3,4,1,2)
    return spatial(torch.cat((torch.zeros_like(e[:,:,:5]),out),2)).float().cpu()


def fit_references(p,ix):
    return torch.stack((coarse(p.carrier[ix]-p.base[ix]),coarse(p.x[ix]-p.pure[ix])),1)


def summary(raw):
    outputs=[]
    for (domain,rep,branch,rate),x in pd.concat((raw,raw.assign(rate=0))).groupby(["modality","repeat","test","rate"]):
        for scope,r in (("all",x),("after5",x[x.lead.ge(6)]),("tail5",x[x.lead.ge(16)])):
            t=r.groupby(["group","file","arm"]).mse.mean().unstack()
            assert len(t)==16
            for ref in t.columns:
                if ref=="aligned":
                    continue
                outputs.append(dict(domain=domain,repeat=rep,test=branch,rate=rate,scope=scope,reference=ref,
                                    **boot(t[["aligned",ref]],gain)))
    out=pd.DataFrame(outputs)
    out.to_csv(OUT/"paired.csv",index=False)
    print(out.query("rate==0 and ((test=='projection' and scope=='all') or (test=='conditioned' and scope=='after5'))")
          [["domain","repeat","test","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


@torch.no_grad()
def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(4)
    note=read_json(ROOT/"issue.json")
    archive,source=panels()
    logs=[]
    mode_scores=[]
    for domain,p in archive.items():
        path=cache(domain)
        assert sha_file(path)==note["sources"][domain]["fingerprint"]
        bundle=torch.load(path,map_location="cpu",weights_only=False)
        ix=bundle["indices"]
        matched=[p.rows[i] for i in ix]
        assert [fingerprint(p.x[i].cpu()) for i in ix]==bundle["observations"]
        for a,b in zip(matched,bundle["rows"]):
            assert all(a[k]==b[k] for k in ("file","rate","boundary","origin"))
        assert len(ix)==32 and len({x["file"] for x in matched})==16
        y=p.target[ix]
        ref=p.base[ix].cpu()
        e=y-p.base[ix]
        c=coarse(settled(e))
        hist=fit_references(p,ix)
        vh,_=projector(hist)
        if not torch.isfinite(vh).all():
            raise ValueError("history reference lost rank")
        meta=SimpleNamespace(rows=matched,target=y.cpu(),mask=torch.ones_like(y[:,0].cpu(),dtype=torch.bool))
        for rep,raw in enumerate(bundle["draws"].cuda()):
            samples=raw-raw.mean(dim=1,keepdim=True)
            assert raw.shape==(len(ix),SAMPLES,2,20,8,16)
            cases=dict(aligned=samples,frame_scrambled=shuffle_frames(samples),space_shift=samples.roll((2,4),dims=(-2,-1)))
            fits={k:projector(a) for k,a in cases.items()}
            if rep==0:
                cached={k:v[0] for k,v in fits.items()}
            else:
                for k,(v,s) in fits.items():
                    consistency=(cached[k]@v.transpose(-2,-1)).square().sum((-2,-1))/RANK
                    for row,z in zip(matched,consistency.mean((1,2)).tolist()):
                        mode_scores.append(dict(domain=domain,arm=k,overlap=z,
                                                **{j:row[j] for j in ("file","group","rate","boundary","origin")}))
            modes={k:ref+oracle(v,c) for k,(v,_) in fits.items()}
            modes.update(frozen_base=ref,history=ref+oracle(vh,c))
            proposals={k:ref+conditioned(a,e) for k,a in cases.items()}
            proposals["frozen_base"]=ref
            for task,preds in (("projection",modes),("conditioned",proposals)):
                for j,a in enumerate(physical_rows(meta,preds,0,0)):
                    logs.append(dict(a,modality=domain,repeat=rep,test=task,boundary=matched[j//20%len(ix)]["boundary"]))
        print(domain,len(ix),"scored",flush=True)
    z=pd.DataFrame(logs)
    assert z.groupby(["modality","file","rate","origin","repeat","test","arm"]).lead.nunique().eq(20).all()
    z.to_csv(OUT/"physical_leads.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(mode_scores).to_csv(OUT/"repeat_overlap.csv",index=False)
    summary(z)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),issue=sha_file(ROOT/"issue.json"),targets=source,rank=RANK,
          rows=len(z),new_native_denoises=0,truth_used_for_both_diagnostics=True,
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
