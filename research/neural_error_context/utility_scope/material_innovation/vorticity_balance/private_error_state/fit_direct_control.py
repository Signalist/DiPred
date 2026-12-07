"""An equal-parameter direct neural control with query-conditioned history encoding."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from acquire_poitiers import sha_file, write
from fit_horizon_state import add_rows, fixed_forecast, open_cache, save_receipt, verify
from fit_measured_scope import STEPS, with_columns
from fit_private import ROOT, OUT as PRIVATE, pack
from fit_signed_state import inputs
from initial_inputs import KEYS, fields, fold, sources
from local_context_operator import SCALE
from private_state import PrivateState
from replicate_middle_direct import draws
from run_innovations import read_json
from score_external import GZIP

OUT = ROOT / "direct_control"
ARM = "immediate_query"


class DirectQuery(PrivateState):
    def forward(self, basis, drive, local, seed, movement, rate):
        q = self.query(drive)[:,:,1:]
        n,c,t,h,w=q.shape
        around=torch.cat((local,seed),dim=1).unsqueeze(2)
        visible=(around+q[:,:10]).transpose(1,2).reshape(n*t,10,h,w)
        origin=self.initialize(visible)
        context=q.transpose(1,2).reshape(n*t,c,h,w)
        state=self.cell(context,origin,origin).reshape(n,t,origin.shape[1],h,w).transpose(1,2)
        dependent=self.read(torch.cat((q,state),dim=1))-self.read(torch.cat((q,torch.zeros_like(state)),dim=1))
        delta=F.interpolate(self.immediate(q)+dependent,size=(19,*basis.shape[-2:]),mode="trilinear",
                            align_corners=True)*SCALE
        weight=self.coefficients[rate-1,1:].transpose(1,2)
        point=(basis[:,:,:,1:]*weight[:,:,None,:,None,None]).sum(dim=1)
        return F.pad(delta+point,(0,0,0,0,1,0)), state


def optimize(out, data, base, target, order, seed, spec):
    if (out/"receipt.json").exists():
        saved=verify(out)
        assert saved["definition"]==spec and read_json(out/"order.json")==order
        return
    torch.manual_seed(seed)
    net=DirectQuery().cuda()
    main=[v for name,v in net.named_parameters() if name!="coefficients"]
    opt=torch.optim.AdamW([dict(params=main),dict(params=[net.coefficients],lr=.008)],
                          lr=.00055,weight_decay=.001)
    records=[]
    start=perf_counter()
    for j,ix in enumerate(order,1):
        delta,features=net(*(x[ix] for x in data))
        predicted=base[ix]+delta
        if j==1:
            assert torch.equal(predicted,base[ix]) and features.var()>0
        loss=((predicted-target[ix])/SCALE).square()
        opt.zero_grad(set_to_none=True)
        loss.mean().backward()
        grad=nn.utils.clip_grad_norm_(net.parameters(),.8)
        local=net.initialize[0].weight.grad.norm()
        if j==2:
            assert local>0
        opt.step()
        stats=(loss.mean(),loss[:,:,0].mean(),loss[:,:,:5].mean(),loss[:,:,-5:].mean(),
               delta.square().mean(),features.var(),grad,local)
        records.append([j,*torch.stack(stats).detach().cpu().tolist()])
        if j in STEPS:
            torch.save(net.state_dict(),out/f"step{j}.pt")
    assert np.isfinite(records).all()
    metrics=["step","mse","first","early5","late5","update_energy","latent_variance","gradient","encoder_gradient"]
    pd.DataFrame(records,columns=metrics).to_csv(out/"train.csv",index=False)
    write(out/"order.json",order)
    save_receipt(out,"receipt.json",definition=spec,updates=len(order),
                 parameters=sum(v.numel() for v in net.parameters()),wall_s=perf_counter()-start)


@torch.inference_mode()
def test(out, data, step):
    point=out/f"step{step}.pt"
    assert sha_file(point)==read_json(out/"receipt.json")["products"][point.name]
    net=DirectQuery().cuda().eval()
    net.load_state_dict(torch.load(point,map_location="cpu",weights_only=True))
    return torch.cat([net(*batch)[0].cpu() for batch in zip(*(x.split(8) for x in data))])


def run(seed):
    p,groups,middle,provenance=sources()
    bank=fields((*p.values(),middle))
    cache=open_cache()
    out=OUT/str(seed)
    out.mkdir(exist_ok=True)
    e=out/"definition.json"
    fresh=dict(code=sha_file(__file__),protocol=sha_file(OUT/"PROTOCOL.md"),
               shared_model=sha_file(ROOT/"private_state.py"),archive=provenance,
               private=sha_file(PRIVATE/"main"/str(seed)/"receipt.json"),seed=seed,steps=list(STEPS))
    if not e.exists():
        write(e,fresh)
    assert read_json(e)==fresh
    rows,fits=[],{}
    for f,held in enumerate(groups):
        a,b,source,panel,legal,ids,scope=fold(p,held,middle,f)
        v=cache["folds"][f]
        assert v["train_rows"]==source["rows"][KEYS].to_dict("records")
        assert v["outer_rows"]==legal["rows"][KEYS].to_dict("records") and scope==v["scope"]
        d,w,z,u=(v[k].cuda() for k in ("primary_train","primary_outer","seed_train","seed_outer"))
        order=draws(a,b,f,seed)
        comparable=PRIVATE/"main"/str(seed)/str(f)/"parallel_seed"
        assert order==read_json(comparable/"order.json")
        dest=out/str(f)
        dest.mkdir(exist_ok=True)
        optimize(dest,pack(source,bank,d,z),fixed_forecast(d,z),source["y"],order,seed,sha_file(e))
        receipts=read_json(dest/"receipt.json")
        assert receipts["parameters"]==read_json(comparable/"receipt.json")["parameters"]
        fits[str(f)]=sha_file(dest/"receipt.json")
        cues=pack(legal,bank,w,u)
        base=fixed_forecast(w,u).cpu()
        y=inputs(panel,ids)
        for step in STEPS:
            predicted=base+test(dest,cues,step)
            assert torch.equal(predicted[:,:,0],base[:,:,0])
            add_rows(rows,y,[(ARM,step,predicted)],scope,seed,f)
        print(seed,f,"matched immediate query evaluated",flush=True)
    frame=with_columns(pd.DataFrame(rows))
    assert frame.groupby(["scope","file","boundary","rate","arm","checkpoint"]).lead.nunique().eq(20).all()
    frame.to_csv(out/"physical_leads.csv.gz",index=False,compression=GZIP)
    save_receipt(out,"receipt.json",definition=sha_file(e),fits=fits,updates=len(fits)*STEPS[-1],
                 new_native_denoises=0,new_confirmation_opened=0)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds",nargs="+",type=int,choices=(42,7,109),default=[42])
    opts=parser.parse_args()
    for seed in opts.seeds:
        run(seed)
