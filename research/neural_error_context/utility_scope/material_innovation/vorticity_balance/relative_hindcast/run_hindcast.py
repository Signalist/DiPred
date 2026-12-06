"""Train short-hindcast conditioned velocity corrections against frozen strong anchors."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from build_issue import HERE,CUTS,load
from fit_material import set_device
from fit_cylinder_state import schedule,verify_clock
from hindcast_model import ARMS, ResidualHead, query, support
from kinematics_data import digest
from motion_controls import SEEDS
from physical_metrics import rows
from run_innovations import KEYS,read_json,write

OUT=HERE/"runs"
STEPS=(240,480,600)
PANELS=("fit","source_held","registered_replay")


class Panel:
    def __init__(self,name,seed):
        obs,idx,truth=load(name)
        self.name=name
        self.idx=idx
        self.truth=truth.cuda()
        self.x=obs["x"].cuda()
        self.base,self.history=(obs["anchors"][seed][k].cuda() for k in ("A","H"))
        self.refs={k:v.cuda() for k,v in obs["references"].items()} if name!="fit" else {}
        self.rates=self.base.new_tensor(idx.rate.to_numpy())
        verify_clock(idx,dict(x=self.x,y=self.truth))
        past=obs["past_issues"].cuda()
        self.q=query(self.x,self.base,self.history,obs["references"]["native"].cuda(),self.rates)
        self.evidence,self.err=support(self.x,past,self.rates)
        target=torch.stack([self.x[:,:,c:c+4] for c in CUTS],1)
        trial=(past-target[:,:,None]).square().mean((1,3,4,5,6))
        weights=(trial+1e-8).reciprocal()
        weights=weights/weights.sum(1,keepdim=True)
        bank=obs["auxiliary"].cuda()
        self.inverse=(bank*weights[:,:,None,None,None,None]).sum(1)

    def predict(self, model, name, ids):
        value="signed" if name=="convex" else "observed" if name=="direct" else name
        return model(self.q[ids],self.evidence[value][ids],self.base[ids],self.history[ids],name)


def observed_diagnostics(p):
    x=p.x
    err=p.err
    a,h,y=p.base,p.history,p.truth
    rate=p.rates[:,None]
    # Source-only risk predictors. The three groups of errors are three observed cutpoints.
    steps=[0,1,4,8]
    r=torch.stack([(x[:,:,19]-x[:,:,19-k]).square().mean((1,2,3)).sqrt() for k in steps[1:]],dim=1)
    core=torch.cat((rate,r,(a-h).square().mean((1,2,3,4)).sqrt()[:,None]),dim=1)
    e=err.reshape(len(x),3,4,2,2,*err.shape[-2:])
    amp=e.square().mean((2,4,5,6)).sqrt().flatten(1)
    signed=e.mean((2,5,6)).flatten(1)
    gap=(y-h).square().mean((1,3,4))-(y-a).square().mean((1,3,4))
    return ({k:v.cpu().numpy() for k,v in dict(raw=core,absolute=torch.cat((core,amp),1),
                    signed=torch.cat((core,amp,signed),1)).items()},gap.cpu().numpy())


def risk_probe(panels):
    young,target=observed_diagnostics(panels[0])
    records=[]
    for mode,data in young.items():
        mean=data.mean(0)
        scale=np.maximum(data.std(0),1e-8)
        design=((data-mean)/scale).astype(np.float64)
        gram=design.T@design+5*np.eye(design.shape[1])
        for lo,hi in ((0,20),(0,5),(15,20)):
            values=target[:,lo:hi].mean(1).astype(np.float64)
            intercept=values.mean()
            beta=np.linalg.solve(gram,design.T@(values-intercept))
            for p in panels[1:]:
                x,y=observed_diagnostics(p)
                estimate=((x[mode]-mean)/scale)@beta+intercept
                actual=y[:,lo:hi].mean(1)
                records.append(p.idx[list(KEYS)].assign(mode=mode,first_lead=lo+1,last_lead=hi,
                                                       predicted_gap=estimate,actual_gap=actual))
    return pd.concat(records,ignore_index=True)


def fit_controls(fit):
    d=fit.history-fit.base
    align=((fit.truth-fit.base)*d).mean((1,3,4)).cpu().numpy()
    norm=d.square().mean((1,3,4)).cpu().numpy()
    p=[]
    for j in range(20):
        p.append(fit.idx[["file","rate"]].assign(lead=j,numerator=align[:,j],denominator=norm[:,j]))
    f=pd.concat(p,ignore_index=True).groupby(["file","rate","lead"])[["numerator","denominator"]].mean()
    scores=f.groupby(level=["rate","lead"]).mean()
    ratio=(scores.numerator/scores.denominator.clip(lower=1e-12)).clip(0,1)
    return {int(r):v.to_list() for r,v in ratio.groupby(level="rate")}


def controls(p,coef):
    a,h,y=p.base,p.history,p.truth
    c=a.new_tensor([coef[int(r)] for r in p.idx.rate])[:,None,:,None,None]
    linear=h-a
    oracle=((y-a)*linear).mean((1,3,4),keepdim=True)/linear.square().mean((1,3,4),keepdim=True).clamp_min(1e-12)
    return dict(p.refs,strong_native=a,strict_history=h,inverse_auxiliary=p.inverse,equal_blend=(a+h)*.5,
                fit_blend=a+c*linear,oracle_blend=a+oracle.clamp(0,1)*linear)


def measures(p,arm,pred,update):
    return [dict(a,checkpoint=update) for a in rows(p.idx[list(KEYS)].to_dict("records"),arm,pred,p.truth,p.base)]


@torch.inference_mode()
def evaluate(model,name,p):
    ids=np.arange(len(p.idx))
    blocks=np.array_split(ids,np.arange(8,len(ids),8))
    return torch.cat([p.predict(model,name,x)[0] for x in blocks])


def train(name,seed,panels,draws,scale,root):
    out=root/name
    out.mkdir(exist_ok=True)
    record=out/"receipt.json"
    if record.exists():
        rec=read_json(record)
        assert all(digest(out/k)==v for k,v in rec["products"].items())
        return rec
    torch.manual_seed(seed)
    m=ResidualHead().cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.0015,weight_decay=.0005)
    fit=panels[0]
    trace=[]
    evidence=[]
    weights={}
    start=perf_counter()
    for update,ids in enumerate(draws,1):
        opt.zero_grad(set_to_none=True)
        prediction,latent=fit.predict(m,name,ids)
        base,history=fit.base[ids],fit.history[ids]
        if update==1:
            expected=base+.5*(history-base) if name=="convex" else base
            assert torch.equal(prediction,expected)
        mse=(prediction-fit.truth[ids]).square().mean((1,3,4))
        loss=(mse.mean(1)/scale[ids]).mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(m.parameters(),3.)
        q=m.query[0].weight.grad.norm()
        e=m.encoder[0].weight.grad.norm()
        if update==4:
            assert min(q.item(),e.item())>0
        opt.step()
        delta=(prediction-base).detach()
        val=torch.stack((loss,mse.mean(),mse[:,0].mean(),mse[:,:5].mean(),mse[:,-5:].mean(),
                         delta.square().mean(),latent.detach().var(),grad,q,e)).detach().cpu().tolist()
        assert np.isfinite(val).all()
        trace.append((update,*val))
        if update in STEPS:
            m.eval()
            for p in panels[1:]:
                value=evaluate(m,name,p)
                evidence.extend(measures(p,name,value,update))
            m.train()
            path=out/f"step{update}.pt"
            torch.save(m.state_dict(),path)
            weights[path.name]=digest(path)
            print(name,seed,update,"fit MSE",round(val[1],8),"seconds",round(perf_counter()-start,1),flush=True)
    columns=("update","loss","mse","first","early5","late5","delta_energy","latent_var","gradient",
             "query_gradient","support_gradient")
    pd.DataFrame(trace,columns=columns).to_csv(out/"train.csv",index=False)
    pd.DataFrame(evidence).to_csv(out/"physical_leads.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    weights.update({k:digest(out/k) for k in ("train.csv","physical_leads.csv.gz")})
    rec=dict(seed=seed,arm=name,updates=len(draws),parameters=sum(p.numel() for p in m.parameters()),
             zero_readout_at_initialization=True,step4_gradients=dict(zip(columns[-2:],trace[3][-2:])),
             physical_leads=len(evidence),products=weights)
    write(record,rec)
    return rec


def main(seed):
    set_device()
    torch.set_num_threads(4)
    torch.backends.cudnn.allow_tf32=True
    root=OUT/str(seed)
    root.mkdir(exist_ok=True,parents=True)
    panels=[Panel(n,seed) for n in PANELS]
    fit=panels[0]
    y,v,index=fit.truth,fit.base,fit.idx
    var=(y-v).square().mean((1,2,3,4)).cpu().numpy()
    normalizers=index.assign(variance=var).groupby(["file","rate"]).variance.mean().groupby("rate").mean()
    scale=v.new_tensor(index.rate.map(normalizers).to_numpy())
    draws=schedule(index,seed,STEPS[-1])
    draw_file=root/"draws.csv"
    pd.DataFrame([dict(update=k+1,file=index.file.iloc[i],position=int(i),rate=index.rate.iloc[i])
                  for k,b in enumerate(draws) for i in b]).to_csv(draw_file,index=False)
    coef=fit_controls(fit)
    diagnostic=risk_probe(panels)
    diagnostic.to_csv(root/"relative_risk.csv",index=False)
    baseline=[a for p in panels[1:] for k,v in controls(p,coef).items() for a in measures(p,k,v,0)]
    refs=root/"references.csv.gz"
    pd.DataFrame(baseline).to_csv(refs,index=False,compression={"method":"gzip","mtime":0})
    proof=dict(code=digest(Path(__file__)),model=digest(HERE/"hindcast_model.py"),
               archive=digest(HERE/"archive.json"),protocol=digest(HERE/"PROTOCOL.md"),draws=digest(draw_file),
               scales=normalizers.to_dict(),coefficients=coef,new_native_denoises=0,independent_confirmation_opened=0)
    lock=root/"lock.json"
    if lock.exists():
        import json
        assert read_json(lock)==json.loads(json.dumps(proof))
    else:
        write(lock,proof)
    arms={arm:train(arm,seed,panels,draws,scale,root) for arm in ARMS}
    assert len({r["parameters"] for r in arms.values()})==1
    write(root/"receipt.json",dict(freeze=digest(lock),seed=seed,
          arms={a:digest(root/a/"receipt.json") for a in ARMS},
          references=digest(refs),relative_risk=digest(root/"relative_risk.csv"),new_native_denoises=0,
          independent_confirmation_opened=0))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed",type=int,choices=SEEDS,default=42)
    main(cli.parse_args().seed)
