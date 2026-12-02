"""Can ordered interactions of spatially disjoint fine velocity modes predict signed coarse-scale errors?"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .full_residual_smoother import Bank
from wake_audit.evaluate import configure


BINS=8
LAG=4
SOURCES=("issued","native","measured_now","measured_past","measured_error")
FEATURES=("base","first","energy","wrong","matched","even","odd")


def fft(v):
    # Time first; spatial modes have unitary normalization on the fixed measured crop.
    return torch.fft.fft2(v.transpose(1,2).double().contiguous(),norm="ortho")


class Triads:
    def __init__(self,device="cuda"):
        ny,nx=16,32
        ky,kx=torch.meshgrid(torch.fft.fftfreq(ny,device=device,dtype=torch.float64),
                             torch.fft.fftfreq(nx,device=device,dtype=torch.float64),indexing="ij")
        radius=(kx.square()+ky.square()).sqrt()
        half=(kx>0)|((kx==0)&(ky>0))
        low=half&(radius<=.125)
        high=(radius>=.17)&(radius<=.46)
        target=low.nonzero()
        q=(half&high).nonzero()
        self.low=target[:,0]*nx+target[:,1]
        self.q=q[:,0]*nx+q[:,1]
        self.high=high
        y=(q[None,:,0]+target[:,None,0])%ny
        x=(q[None,:,1]+target[:,None,1])%nx
        self.shifted=y*nx+x
        valid=high[y,x]
        signed_angle=torch.atan2(ky[q[:,0],q[:,1]],kx[q[:,0],q[:,1]])
        angle=((signed_angle+torch.pi/2)*4/torch.pi).long().clamp(0,3)
        bins=angle+4*(radius[q[:,0],q[:,1]]>=.30)
        masks=torch.nn.functional.one_hot(bins,BINS)[None]*valid[:,:,None]
        self.mix=(masks/masks.sum(1,keepdim=True).clamp_min(1).sqrt()).to(torch.complex128)
        self.transverse=torch.stack((ky,kx))/radius.clamp_min(1e-12)
        self.shape=(ny,nx)

    def small(self,v):
        return fft(v).flatten(-2)[:,:,:,self.low].transpose(2,3)

    def high_rot(self,v):
        spectrum=fft(v)
        return (1j*(spectrum*self.transverse).sum(2)*self.high).flatten(-2)

    def block(self,h,ticks,scale):
        now=h[:,ticks]
        prev=h[:,ticks-LAG]
        a,b=now[:,:,self.shifted],now[:,:,self.q][:,:,None]
        olda,oldb=prev[:,:,self.shifted],prev[:,:,self.q][:,:,None]
        def mix(z):
            return torch.einsum("btkn,knd->btkd",z,self.mix)
        first=mix(a)
        norm=scale[:,None,None,None]
        energy=mix(b.expand_as(a).abs().square().to(a.dtype))/norm
        matched=mix(a*b.conj())/norm
        lead=mix(a*oldb.conj())/norm
        trail=mix(olda*b.conj())/norm
        wrong=matched.roll(1,2)
        return first,energy,wrong,matched,(lead+trail)*.5,(lead-trail)*.5

    def audit(self):
        torch.manual_seed(67)
        v=torch.randn(1,2,26,16,32,device=self.low.device,dtype=torch.float64)
        spec=fft(v)
        low=spec*(~self.high)
        pure=torch.fft.ifft2(low,norm="ortho").real.transpose(1,2)
        leakage=float(self.high_rot(pure).abs().max())
        h=self.high_rot(v)
        t=torch.arange(4,24,device=self.low.device)
        one=v.new_ones(1)
        terms=self.block(h,t,one)
        moved=self.block(self.high_rot(v.roll((2,3),(-2,-1))),t,one)
        iy=self.low//32
        ix=self.low%32
        angle=-2*torch.pi*(2*iy.double()/16+3*ix.double()/32)
        rotation=torch.exp(1j*angle)[None,None,:,None]
        shift_error=float((moved[3]-terms[3]*rotation).abs().max())
        even_error=float((moved[4]-terms[4]*rotation).abs().max())
        odd_error=float((moved[5]-terms[5]*rotation).abs().max())
        forward=self.block(h[:,[4,4,4,4,8]],torch.tensor([4],device=v.device),one)
        reverse=self.block(h[:,[8,8,8,8,4]],torch.tensor([4],device=v.device),one)
        reversal=max(float((forward[4]-reverse[4]).abs().max()),float((forward[5]+reverse[5]).abs().max()))
        assert max(leakage,shift_error,even_error,odd_error,reversal)<1e-9
        return dict(low_only_fine_response=leakage,matched_translation_error=shift_error,
                    ordered_translation_error=odd_error,lag_swap_error=reversal,coarse_modes=len(self.low))


GROUPS={
    "base":["base"],
    "linear":["base","first"],
    "energy":["base","first","energy"],
    "wrong":["base","first","energy","wrong"],
    "matched":["base","first","energy","matched"],
    "symmetric":["base","first","energy","matched","even"],
    "ordered":["base","first","energy","matched","even","odd"],
}


def select(arm):
    return [i*BINS+j for i,name in enumerate(FEATURES) if name in GROUPS[arm] for j in range(BINS)]


class Fields:
    def __init__(self,bank,idx,triads):
        def stack(v):
            return v[idx].transpose(1,2).flatten(2,3)
        truth,p,b=stack(bank.truth),stack(bank.issued),stack(bank.raw)
        initial=p[:,:,:20].mean(2,keepdim=True)
        self.p,self.b,self.y=[triads.small(v) for v in (p,b,truth-p)]
        self.high={key:triads.high_rot(v-initial) for key,v in (("issued",p),("native",b),("measured_now",truth))}
        self.high["measured_past"]=self.high["measured_now"]
        self.high["measured_error"]=self.high["measured_now"]-self.high["issued"]
        h=self.high["issued"][:,:20,:,]
        self.scale=h[:,:,triads.q].abs().square().mean((1,2)).clamp_min(1e-6).sqrt()
        self.triads=triads

    def design(self,j,source):
        ticks=torch.arange(20,device=self.scale.device)+20*(j+1)
        low=torch.cat((self.p[:,ticks],self.b[:,ticks],self.p[:,ticks-LAG],self.b[:,ticks-LAG]),-1)
        t=ticks-20 if source=="measured_past" else ticks
        extra=self.triads.block(self.high[source],t,self.scale)
        return torch.cat((low,*extra),-1),self.y[:,ticks]


def mean_wave(value):
    return value-value.mean(1,keepdim=True)


def train(bank,grid,tr,seed):
    moments={}
    nfiles=tr.groupby("condition").file.nunique().to_dict()
    for _,part in tr.groupby("file"):
        idx=torch.tensor(part.index.values,device="cuda")
        values=Fields(bank,idx,grid)
        weight=1/(len(part)*nfiles[part.condition.iloc[0]])
        for j in range(1,10):
            for source in SOURCES:
                x,y=values.design(j,source)
                for kind,z in (("wave",mean_wave(torch.cat((x,y),-1))),("mean",torch.cat((x,y),-1).mean(1,keepdim=True))):
                    a=z.permute(2,0,1,3).flatten(1,2)
                    stat=(a.mH@a)*weight/z.size(1)
                    key=min(j,3),source,kind
                    if key in moments:
                        moments[key]+=stat
                    else:
                        moments[key]=stat
    weights={}
    for key,m in moments.items():
        for arm in GROUPS:
            ids=select(arm)
            xx=m[:,ids][:,:,ids]
            d=xx.diagonal(dim1=1,dim2=2).real
            reg=.035*(d+.001*d.mean(1,keepdim=True)).clamp_min(1e-20)
            w=torch.linalg.solve(xx+torch.diag_embed(reg),m[:,ids,-2:])
            weights[key+(arm,)]=w.contiguous()
    torch.save({k:v.cpu() for k,v in weights.items()},ROOT/"weights"/f"full_residual_frequency_interactions_{seed}.pt")
    return weights


def score(bank,grid,weights,table,role,seed):
    rows=[]
    for _,part in table.groupby("file"):
        idx=torch.tensor(part.index.values,device="cuda")
        fields=Fields(bank,idx,grid)
        for source in SOURCES:
            means={arm:[] for arm in GROUPS}
            ys=[]
            for j in range(1,10):
                x,y=fields.design(j,source)
                means_y=y.mean(1)
                ys.append(means_y)
                for kind,xx,yy in (("wave",mean_wave(x),mean_wave(y)),("mean",x.mean(1,keepdim=True),means_y[:,None])):
                    for arm in GROUPS:
                        w=weights[min(j,3),source,kind,arm]
                        delta=torch.einsum("btkf,kfc->btkc",xx[:,:,:,select(arm)],w)
                        energy=delta.abs().square().sum((2,3)).mean(1)/512
                        dot=(delta.conj()*yy).real.sum((2,3)).mean(1)/512
                        denom=bank.mse[idx,j]
                        if kind=="mean":
                            means[arm].append(delta[:,0])
                        for metadata,g,p,c in zip(part.itertuples(),(2*dot-energy).tolist(),denom.tolist(),energy.tolist()):
                            rows.append(dict(role=role,seed=seed,file=metadata.file,condition=metadata.condition,origin=metadata.origin,
                                             window=j+1,component=kind,source=source,arm=arm,gain=g,mse=p,action_power=c))
            # Disjoint partition of the mean correction into its trajectory-constant and changing parts.
            y=torch.stack(ys,1)
            for arm,frames in means.items():
                z=torch.stack(frames,1)
                for kind,xx,yy in (("changing_mean",mean_wave(z),mean_wave(y)),("trajectory_mean",z.mean(1,keepdim=True),y.mean(1,keepdim=True))):
                    power=xx.abs().square().sum((2,3)).mean(1)/512
                    dot=(xx.conj()*yy).real.sum((2,3)).mean(1)/512
                    for metadata,g,p,c in zip(part.itertuples(),(2*dot-power).tolist(),bank.mse[idx,1:].mean(1).tolist(),power.tolist()):
                        rows.append(dict(role=role,seed=seed,file=metadata.file,condition=metadata.condition,origin=metadata.origin,
                                         window=0,component=kind,source=source,arm=arm,gain=g,mse=p,action_power=c))
    return pd.DataFrame(rows)


def summarize(d):
    index=["role","seed","source","component","arm"]
    vals=["gain","mse","action_power"]
    out=[]
    for period,subset in (("21-200",d),("W2",d[d.window==2]),("W5",d[d.window==5]),("161-200",d[d.window>=9])):
        re=subset.groupby(index+["condition","file"])[vals].mean().groupby(index+["condition"]).mean()
        eq=re.groupby(index).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((re,eq)).reset_index()
        s["gain_pct"]=100*s.gain/s.mse
        out.append(s.assign(period=period))
    return pd.concat(out,ignore_index=True)


@torch.inference_mode()
def main(seeds):
    grid=Triads()
    audit=grid.audit()
    bank=Bank()
    for seed in seeds:
        tr=bank.fit[bank.fit.origin_seed==seed]
        held=bank.held[bank.held.origin_seed==seed]
        w=train(bank,grid,tr,seed)
        d=pd.concat([score(bank,grid,w,table,role,seed) for table,role in ((tr,"fit"),(held,"held"))])
        name=f"full_residual_frequency_interactions_{seed}"
        d.to_csv(ROOT/"results"/(name+"_records.csv.gz"),index=False)
        s=summarize(d)
        s.to_csv(ROOT/"results"/(name+"_summary.csv"),index=False)
        print(seed,s.query('role=="held" and condition=="equal_Re" and component=="wave" and period=="21-200"').pivot(
            index="arm",columns="source",values="gain_pct").round(3).to_string(),flush=True)
    (ROOT/"results/full_residual_frequency_interactions_audit.json").write_text(json.dumps(audit,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.seeds)
