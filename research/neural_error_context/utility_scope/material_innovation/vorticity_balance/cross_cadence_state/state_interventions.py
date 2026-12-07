"""Intervene on recurrent memory while holding the output decoder and base fixed."""
from dataclasses import dataclass
import inspect

import pandas as pd
import torch
import torch.nn.functional as F

from acquire_poitiers import sha_file,write
from cf_archive import canonical
from fit_confidence import clock_apply
from fit_cylinder_state import features
from history_basis import native_defaults
from freeze_states import BASE,CALIBRATED,RAW,RECEIPT,ROOT,read
from run_innovations import read_json
from run_transfer import CALIBRATION
from sampling_context.score_context import boot,gain
from score_external import GZIP
from score_frozen import valid
from sequence_model import ResidualState,UNIT,synthesize
from spectral_phase_data import load as panels
from train_prefix import configure

OUT=ROOT/"interventions"
SEEDS=(42,7,109)


@dataclass
class State:
    observed: torch.Tensor
    local: torch.Tensor
    initial: torch.Tensor
    query: torch.Tensor
    state: torch.Tensor
    previous: torch.Tensor


def trace(model,query,initial):
    z=[]
    pre=[]
    for q in query.unbind(2):
        pre.append(initial)
        target=model.evolve(initial,q)
        z.append(target)
        initial=torch.cat((initial[:,target.shape[1]:],target),1)
    return torch.stack(z,dim=2),torch.stack(pre,dim=2)


def capture(model,history,current):
    observed=F.silu(model.history(history))
    local=F.silu(model.local(current))
    bank=model.full_window(local.flatten(1,2))
    initial=model.initial(torch.cat((observed,bank),1)).tanh()
    query=model.frame(local)
    z,pre=trace(model,query,initial)
    return State(observed,local,initial,query,z,pre)


def readout(model,state,local,observed):
    seen=observed.unsqueeze(2).expand_as(local)
    h=F.silu(model.decode(torch.cat((state,local,seen),dim=1)))
    return synthesize(model.output(h)*UNIT)


def eligible(rows,target,observations):
    index=pd.DataFrame(rows)
    keys=["file","boundary"]
    fast=index[index.rate.eq(1)].sort_values(keys)
    slow=index[index.rate.eq(2)].sort_values(keys)
    assert fast[keys].equals(slow[keys].set_axis(fast.index))
    i,j=fast.index.tolist(),slow.index.tolist()
    assert torch.equal(observations[i,:,1::2],observations[j,:,-10:])
    assert torch.equal(target[i,:,1::2],target[j,:,:10])
    return i,j


def feed_once(model,z,q):
    b,_,t,h,w=q.shape
    a=z.transpose(1,2).reshape(b*t,-1,h,w)
    v=q.transpose(1,2).reshape(b*t,-1,h,w)
    d=model.evolve(a,v)
    return d.reshape(b,t,-1,h,w).transpose(1,2)


def cross_states(model,pieces,dest,source,step,other):
    recv=pieces.state[dest][:,:,step]
    donor=pieces.state[source][:,:,other]
    alt=donor.roll(3,dims=2)
    q=pieces.query[dest][:,:,step]
    init=pieces.initial[dest]
    same=feed_once(model,pieces.previous[dest][:,:,step],q)
    assert (same-recv).abs().max()<5e-5
    reset=feed_once(model,init[:,:,None].expand_as(pieces.previous[dest][:,:,step]),q)
    new_init,_=trace(model,pieces.query[dest],pieces.initial[source])
    new_query=feed_once(model,pieces.previous[dest][:,:,step],pieces.query[source][:,:,other])
    return dict(local_state=recv,reset_state=reset,aligned_state=donor,displaced_state=alt,
                swapped_initial=new_init[:,:,step],swapped_query=new_query)


def slow_memory(model,pieces,dest,source):
    future=list(range(4,10))
    def read(lag_indexes):
        return torch.stack([torch.cat([pieces.state[source,:,i] for i in indexes],1)
                            for indexes in lag_indexes],2)
    matched=read([list(range(2*j-7,2*j,2)) for j in future])
    wrong=read([list(range(2*j-3,2*j+1)) for j in future])
    q=pieces.query[dest][:,:,future]
    own=pieces.previous[dest][:,:,future]
    state=feed_once(model,own,q)
    assert (state-pieces.state[dest][:,:,future]).abs().max()<5e-5
    return dict(local_memory=state,matched_memory=feed_once(model,matched,q),
                dense_memory=feed_once(model,wrong,q)),future


def encode(model,features,ids,lead,states,base,index,clock,matched_norm=False):
    local=features.local[ids][:,:,lead]
    seen=features.observed[ids]
    frame={k:readout(model,z,local,seen) for k,z in states.items()}
    if matched_norm:
        recipient=frame["local_state"]
        reset=frame["reset_state"]
        ref=(recipient-reset).square().mean((1,3,4),keepdim=True).sqrt()
        for k in ("aligned_state","displaced_state"):
            delta=frame[k]-reset
            size=delta.square().mean((1,3,4),keepdim=True).sqrt()
            adjusted=delta*(ref/size.clamp_min(1e-12))
            check=adjusted.square().mean((1,3,4),keepdim=True).sqrt()
            torch.testing.assert_close(check,ref,rtol=1e-5,atol=1e-8)
            frame[f"{k}_norm"]=reset+adjusted
    # Clock coefficients are already fixed on source data. Unscored frames are unused.
    c=base[ids]
    out={}
    for arm,d in frame.items():
        full=torch.zeros_like(c)
        full[:,:,lead]=d
        out[arm]=clock_apply(clock,index.iloc[ids],c,full)[0][:,:,lead].cpu()
    return out


def values(domain,seed,rate,scope,index,ids,lead,y,base,fields):
    t=y[ids][:,:,lead]
    c=base[ids][:,:,lead].cpu()
    q=[]
    for arm,p in {**fields,"frozen_spatial":c}.items():
        e=p-t
        g=p-c
        error=e.square().mean((1,3,4)).tolist()
        corr=(g*(t-c)).mean((1,3,4)).tolist()
        power=g.square().mean((1,3,4)).tolist()
        for a,b,d,(_,r) in zip(error,corr,power,index.iloc[ids].iterrows()):
            record={k:r[k] for k in ("file","origin","group","boundary")}
            q.extend(dict(record,domain=domain,seed=seed,rate=rate,scope=scope,arm=arm,lead=j+1,
                          physical_step=(j+1)*rate,mse=x,dot=z,energy=u)
                     for j,x,z,u in zip(lead,a,b,d))
    return q


def compare(t):
    out=[]
    for (domain,rate,scope),a in t.groupby(["domain","rate","scope"]):
        local="local_state" if scope=="common" else "local_memory"
        for subset,b in (("all",a),("early",a[a.physical_step.le(10)]),("late",a[a.physical_step.gt(10)])):
            if not len(b):
                continue
            for seed,v in ((0,b),*b.groupby("seed")):
                p=v.groupby(["group","file","arm"]).mse.mean().unstack()
                assert len(p)==16
                for arm in sorted(set(p)-{local,"frozen_spatial"}):
                    matched_ref={"aligned_state":"displaced_state","aligned_state_norm":"displaced_state_norm"}
                    refs=(local,matched_ref[arm]) if arm in matched_ref else (local,)
                    if arm=="matched_memory":
                        refs+=("dense_memory",)
                    for ref in refs:
                        out.append(dict(domain=domain,rate=rate,scope=scope,subset=subset,seed=seed,arm=arm,
                                        reference=ref,**boot(p[[arm,ref]],gain)))
    table=pd.DataFrame(out)
    table.to_csv(OUT/"paired.csv",index=False)
    print(table.query("seed==0 and subset=='all'")[["domain","rate","scope","arm","reference","effect_pct","file_lo","file_hi"]].to_string(index=False),flush=True)


@torch.no_grad()
def main():
    configure()
    native_defaults()
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    data,source=panels()
    log=[]
    parity=[]
    definitions=read_json(CALIBRATION)["candidates"]
    for domain,p in data.items():
        a=read(domain)
        valid(p,a)
        idx=pd.DataFrame(a["rows"])
        y=p.target.cpu()
        fast,slow=eligible(a["rows"],y,a["bank"]["x"])
        bank={k:v.cuda() for k,v in a["bank"].items()}
        fast_leads=list(range(1,20,2))
        slow_leads=list(range(10))
        for seed in SEEDS:
            f,_=canonical("support",seed)
            history_input,local_input=features(bank,idx,RAW)
            trace_blocks=[capture(f,h,q) for h,q in zip(history_input.split(4),local_input.split(4))]
            z=State(**{k:torch.cat([getattr(v,k) for v in trace_blocks]) for k in State.__annotations__})
            center=bank[BASE]
            clock={int(k):v for k,v in definitions[str(seed)]["fit_clock"].items()}
            delta=readout(f,z.state,z.local,z.observed)
            reference=a["forecasts"][str(seed)][CALIBRATED]
            expected=clock_apply(clock,idx,center,delta)[0].cpu()
            diff=(reference-expected).abs()
            assert diff.max()<5e-5 and diff.square().mean().sqrt()<3e-6,(seed,diff.max().item(),diff.square().mean().sqrt().item())
            parity.append(dict(domain=domain,seed=seed,frozen_max=diff.max().item(),frozen_rms=diff.square().mean().sqrt().item()))
            for rate,dest,src,lead,other in ((1,fast,slow,fast_leads,slow_leads),(2,slow,fast,slow_leads,fast_leads)):
                c=cross_states(f,z,dest,src,lead,other)
                d=encode(f,z,dest,lead,c,center,idx,clock,matched_norm=True)
                torch.testing.assert_close(d["local_state"],reference[dest][:,:,lead],rtol=1e-6,atol=5e-5)
                log.extend(values(domain,seed,rate,"common",idx,dest,lead,y,center,d))
            m,lead=slow_memory(f,z,slow,fast)
            d=encode(f,z,slow,lead,m,center,idx,clock)
            log.extend(values(domain,seed,2,"memory",idx,slow,lead,y,center,d))
        print(domain,len(fast),"matched pairs scored",flush=True)
    t=pd.DataFrame(log)
    assert not t.duplicated(["domain","file","origin","rate","seed","scope","arm","lead"]).any()
    t.to_csv(OUT/"raw.csv.gz",index=False,compression=GZIP)
    pd.DataFrame(parity).to_csv(OUT/"parity.csv",index=False)
    compare(t)
    write(OUT/"receipt.json",dict(code=sha_file(__file__),model=sha_file(inspect.getfile(ResidualState)),
          issue=sha_file(RECEIPT),sources=source,new_native_denoises=0,only_offline_interventions=True,rows=len(t),
          products={p.name:sha_file(p) for p in OUT.iterdir() if p.name!="receipt.json"}))


if __name__=="__main__":
    main()
