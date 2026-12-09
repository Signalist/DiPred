"""Separate trained support effects from sensitivity under the same fitted weights."""

import pandas as pd
import numpy as np
import torch

from differential_data import Support
from fit_dynamic import setup
from fit_phase import GZIP, save, trusted
from innovation_packets import numeric_inputs
from score_innovation_assay import files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

from clock_support import fill, prepare
from field_data import development
from run_context import COVERAGE, HERE, OUT, READERS, TENDENCY
from spatial_model import haar


DEST=OUT/"support_interventions"


@torch.no_grad()
def recalculate(p):
    raw,m,_=numeric_inputs()
    h=Support()
    x=raw["x"].cuda()
    rate=torch.as_tensor(m.rate.to_numpy(),device=x.device)
    error,_=prepare(x,rate,h)
    control=error.roll((x.shape[-2]//4,x.shape[-1]//2),dims=(-2,-1))
    b=p["center"]
    packet=dict(query=p["query"]["empty_recurrent"],scale=p["scale"],base=b)
    active=fill(packet,haar(error/p["scale"]))
    shifted=fill(packet,haar(control/p["scale"]))
    produced={}
    step=384
    for reader,kind in READERS.items():
        net=kind().cuda()
        modes=("signed","same_weights_empty","same_weights_shifted","retrained_empty")
        bundle={mode:torch.empty_like(b) for mode in modes}
        for group,subset in m.groupby("group"):
            idx=subset.index.to_numpy()
            fit=OUT/str(int(group))/f"{reader}_signed"
            trusted(fit,f"step{step}.pt")
            weights=torch.load(fit/f"step{step}.pt",map_location="cpu",weights_only=True)
            net.load_state_dict(weights)
            for mode,q in zip(modes[:3],(active,packet,shifted)):
                d,_=net(q["query"][idx],q["scale"][idx],True)
                bundle[mode][idx]=b[idx]+d
            ref=(COVERAGE/str(int(group))/"mixed_w16" if reader=="direct" else TENDENCY/str(int(group))/"mean_tendency")
            trusted(ref,f"step{step}.pt")
            net.load_state_dict(torch.load(ref/f"step{step}.pt",map_location="cpu",weights_only=True))
            d,_=net(packet["query"][idx],packet["scale"][idx],True)
            bundle["retrained_empty"][idx]=b[idx]+d
        produced[reader]=bundle
    return m,produced


def evaluate(p,m,bundles):
    y=p["truth"]
    keys=m[["file","group","origin","boundary","rate"]]
    out=[]
    for reader,v in bundles.items():
        base=v["retrained_empty"]
        original=v["signed"]
        goal=y-base
        for mode,pred in v.items():
            diff=pred-base
            mse=(y-pred).square().mean((1,3,4))
            energy=diff.square().mean((1,3,4))
            corr=(goal*diff).mean((1,3,4))
            altered=(original-pred).square().mean((1,3,4))
            pre=goal.square().mean((1,3,4))
            torch.testing.assert_close(mse,pre-2*corr+energy,rtol=8e-6,atol=5e-9)
            rows=keys.loc[keys.index.repeat(20)].reset_index(drop=True)
            out.append(rows.assign(reader=reader,arm=mode,seed=42,lead=np.tile(np.arange(1,21),len(keys)),
                      mse=mse.cpu().numpy().ravel(),empty_mse=pre.cpu().numpy().ravel(),
                      energy=energy.cpu().numpy().ravel(),alignment=corr.cpu().numpy().ravel(),
                      changed_action_mse=altered.cpu().numpy().ravel()))
    return pd.concat(out,ignore_index=True)


def run():
    setup()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    kind,p=next(development(Support()))
    assert kind=="strong"
    m,predictions=recalculate(p)
    q=evaluate(p,m,predictions)
    trusted(OUT,"leads.csv.gz")
    previous=pd.read_csv(OUT/"leads.csv.gz").query('checkpoint==384')
    k=["file","group","origin","boundary","rate","seed","lead"]
    for reader,v in q.groupby("reader"):
        for alias,label in (("signed",f"{reader}_signed"),("retrained_empty",f"{reader}_empty")):
            a=v[v.arm.eq(alias)].merge(previous[previous.arm.eq(label)],on=k,validate="one_to_one")
            assert len(a)==52*20
            np.testing.assert_allclose(a.mse_x,a.mse_y,rtol=6e-7,atol=3e-9)
    rows=[]
    for decoder,v in q.groupby("reader"):
        for s,z in (("full",v),("fast_first",v[v.rate.eq(1)&v.lead.eq(1)]),
                    ("slow_first",v[v.rate.eq(2)&v.lead.eq(1)])):
            f=files(z,["arm"],("mse","empty_mse","energy","alignment","changed_action_mse"))
            w=f.mse.unstack("arm")
            all_=f.groupby(level="arm").mean()
            for a,b in (("signed","retrained_empty"),("signed","same_weights_empty"),("signed","same_weights_shifted")):
                ref=all_.loc[b]
                rows.append(dict(reader=decoder,scope=s,arm=a,reference=b,
                                 difference_rms=float(ref.changed_action_mse**.5),
                                 change_energy_pct_of_empty_risk=100*ref.energy/ref.empty_mse,
                                 **boot(w[[a,b]],gain)))
    DEST.mkdir(exist_ok=True)
    q.to_csv(DEST/"leads.csv.gz",index=False,compression=GZIP)
    stat=pd.DataFrame(rows)
    stat.to_csv(DEST/"paired.csv",index=False)
    save(DEST,code=filestamp(__file__),source=filestamp(OUT/"receipt.json"),
         diagnostic_only=True,new_native_denoises=0,new_confirmation_opened=0)
    print(stat.query('scope=="full"').round(6).to_string(index=False),flush=True)


if __name__=="__main__":
    run()
