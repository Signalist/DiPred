"""Compare the predictive value of local rotation phases with the waves already issued by the strong corrector."""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from .data import ROOT
from .full_residual_local_phase import LocalPhase, Packets, complex_field, path
from .full_residual_smoother import Bank, Propagator, coeff, middle
from .full_residual_smoother_scores import calibrated
from wake_audit.evaluate import configure


def wave(x,dim):
    return x-x.mean(dim,keepdim=True)


def phase_with_amplitude(angle,amplitude):
    a,v=complex_field(angle),complex_field(amplitude)
    result=a/a.abs().clamp_min(1.e-9)*v.abs()
    return wave(torch.stack((result.real,result.imag),3),1)


def load_net(view,seed):
    net=LocalPhase(view).cuda().eval()
    net.load_state_dict(torch.load(path(view,seed),map_location="cuda")["model"])
    return net


def gram(terms,den):
    fields=torch.stack(terms,1).flatten(2).double()
    return fields@fields.transpose(1,2)/den


def collect(bank,basis,view,seed):
    net=load_net(view,seed)
    op=Propagator.__new__(Propagator)
    op.filters={k:t.double() for k,t in torch.load(ROOT/"weights/full_residual_smoother_operator.pt",map_location="cuda").items()}
    rows=[]
    for role,table in (("fit",bank.new),("held",bank.held)):
        for lo in range(0,len(table),12):
            part=table.iloc[lo:lo+12]
            idx=torch.tensor(part.index.values,device="cuda")
            seq=lambda a:a[idx].transpose(1,2).flatten(2,3)
            published=seq(bank.issued)
            obs=seq(bank.truth)
            issued=basis.encode(published)
            physical=basis.encode(obs)
            for j in range(1,10):
                start=20*j+10
                past=wave(issued[:,start:start+10],1)
                target=wave(physical[:,start:start+10],1)
                age=torch.full_like(idx,j)
                state,y=bank.labels(idx,age)
                current=coeff(bank.issued[idx,j+1],20)
                native=coeff(bank.raw[idx,j+1],20)
                def propagate(q):
                    local=middle(coeff(basis.decode(q),10)).double()
                    return op.apply(local,age)
                parent_drive=propagate(past)
                def predict(context,gap):
                    lens=torch.full_like(age,gap)
                    perms=np.stack([np.random.default_rng(seed+int(i)*61+j).permutation(20) for i in part.index])
                    return net(context,lens,torch.tensor(perms,device="cuda"))
                variants={"initial":predict(issued[:,:20],start-20),"measured_packet":target}
                for gap in (0,5,10,30):
                    end=start-gap
                    if end<20:
                        continue
                    for origin,all_q in (("measured",physical),("issued",issued)):
                        variants[f"{origin}_{gap}"]=predict(all_q[:,end-20:end],gap)
                for key in ("initial","issued_0","measured_packet"):
                    prediction=variants[key]
                    variants[key+"_phase"]=phase_with_amplitude(prediction,past)
                    variants[key+"_amplitude"]=phase_with_amplitude(past,prediction)
                for arm,pred in variants.items():
                    a=propagate(pred)
                    child=gram((current,native,parent_drive,a,y),2*20*16*32)
                    rotation=gram((past,pred,target),target[0].numel())
                    for level,m,den in (("child",child,bank.mse[idx,j]),("rotation",rotation,rotation[:,-1,-1])):
                        for entry,matrix,power in zip(part.itertuples(),m.cpu().numpy(),den.tolist()):
                            r=dict(role=role,view=view,seed=seed,file=entry.file,condition=entry.condition,
                                   origin_seed=entry.origin_seed,origin=entry.origin,window=j+1,stage=min(j,3),
                                   arm=arm,level=level,mse=power)
                            for u in range(len(matrix)):
                                for v in range(u,len(matrix)):
                                    r[f"g{u}{v}"]=matrix[u,v]
                            rows.append(r)
    return pd.DataFrame(rows)


def summarize(d):
    scores=[]
    weights={}
    for (arm,level,stage),q in d.groupby(["arm","level","stage"]):
        dim=3 if level=="rotation" else 5
        m=np.empty((len(q),dim,dim))
        for i in range(dim):
            for j in range(i,dim):
                m[:,i,j]=m[:,j,i]=q[f"g{i}{j}"]
        fit=q[q.role=="fit"]
        w=1/(fit.groupby("condition").file.transform("nunique")*fit.groupby("file").file.transform("size"))
        stat=np.average(m[q.role=="fit"],axis=0,weights=w)
        base,all_w=calibrated(stat)
        def gain(v):
            return 2*m[:,:-1,-1]@v-np.einsum("i,nij,j->n",v,m[:,:-1,:-1],v)
        b,c=gain(base),gain(all_w)
        weights[arm,level,stage]=(base,all_w)
        scores.append(q.assign(unit_gain=2*m[:,-2,-1]-m[:,-2,-2],base_gain=b,combined_gain=c,increment=c-b))
    z=pd.concat(scores)
    keys=["role","arm","level","view","seed"]
    vals=["mse","unit_gain","base_gain","combined_gain","increment"]
    out=[]
    for label,sub in (("21-200",z),("W2",z[z.window==2]),("W5",z[z.window==5]),("161-200",z[z.window>=9])):
        re=sub.groupby(keys+["condition","file"])[vals].mean().groupby(keys+["condition"]).mean()
        eq=re.groupby(keys).mean().assign(condition="equal_Re").set_index("condition",append=True)
        s=pd.concat((re,eq)).reset_index()
        for name in vals[1:]:
            s[name+"_pct"]=100*s[name]/s.mse
        out.append(s.assign(period=label))
    return pd.concat(out,ignore_index=True),weights


@torch.inference_mode()
def audit(basis,net):
    torch.manual_seed(225)
    x=torch.randn(4,20,*basis.shape,device="cuda")
    theta=.8
    def rotate(a):
        z=complex_field(a)*complex(np.cos(theta),np.sin(theta))
        return torch.stack((z.real,z.imag),3)
    gaps=torch.tensor([0,5,10,30],device="cuda")
    perm=torch.arange(20,device="cuda").expand(4,-1)
    p=net(x,gaps,perm)
    actual=net(rotate(x),gaps,perm)
    err=float((actual-rotate(p)).square().mean()/p.square().mean().clamp_min(1e-15))
    constant=torch.ones(2,2,20,16,32,device="cuda")
    leakage=float(basis.encode(constant).abs().max())
    assert err<.001 and leakage<1e-7,(err,leakage)
    exact=phase_with_amplitude(wave(x,1),wave(x,1))
    assert (exact-wave(x,1)).abs().max()<2e-6
    return dict(common_phase_rotation_relative_mse=err,constant_velocity_response_max=leakage)


@torch.inference_mode()
def main(views,seeds):
    bank=Bank()
    basis=Packets()
    for seed in seeds:
        for view in views:
            tag=f"full_residual_phase_distance_{view}_{seed}"
            d=collect(bank,basis,view,seed)
            d.to_csv(ROOT/"results"/(tag+"_records.csv.gz"),index=False)
            s,w=summarize(d)
            s.to_csv(ROOT/"results"/(tag+"_summary.csv"),index=False)
            torch.save(w,ROOT/"weights"/(tag+".pt"))
            checks=audit(basis,load_net(view,seed))
            (ROOT/"results"/(tag+"_audit.json")).write_text(json.dumps(checks,indent=2)+"\n")
            part=s.query('role=="held" and condition=="equal_Re" and period=="21-200" and level=="child"')
            print(seed,view,dict(zip(part.arm,part.increment_pct.round(3))),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--views",nargs="+",default=["ordered","shuffled"])
    p.add_argument("--seeds",nargs="+",type=int,default=[42,7])
    args=p.parse_args()
    configure("cuda")
    main(args.views,args.seeds)
