import pytest
import torch
from .common import Bank,configure,previous,physical_weights,components,PRIMARY,WEIGHTS
from .matched import readout
from .evaluate import forecast,load_models

@pytest.fixture(scope="module")
def example():
    configure()
    bank=Bank("val","dipred");ix=bank.warm[:2]
    h,b,m,_=bank.inputs(ix,1)
    return h,b,m[:,0],bank.h[bank.ix[ix,0]],bank.b[bank.ix[ix,0]]

def test_condition_masks_and_lead_support(example):
    h,b,r,early,old=example
    models=load_models("dipred")
    for name in ("none","earlier_observation","previous_prediction"):
        def run(residual,prev,obs):
            return readout(models[name],h,b,residual=residual,previous_prediction=prev,earlier_observation=obs)
        expected=run(r,old,early)
        assert torch.equal(expected,run(r*31,old,early))
        if name!="earlier_observation":assert torch.equal(expected,run(r,old,-early))
        if name!="previous_prediction":assert torch.equal(expected,run(r,-old,early))
    pert=r.clone();pert[:,:,5]+=.125
    d=readout(models["diagonal"],h,b,residual=pert)-readout(models["diagonal"],h,b,residual=r)
    assert d[:,:,5].abs().max()>1e-6
    assert not torch.cat([d[:,:,:5],d[:,:,6:]],2).any()
    out=forecast(models,h,b)
    assert all(torch.equal(value,b) for value in out.values())

def test_time_and_spatial_projections(example):
    h,b,r,_,_=example;models=load_models("dipred")
    scale=r.square().mean().sqrt()
    dt=scale*torch.randn_like(r);dt=dt-dt.mean(2,keepdim=True)
    constant=scale*torch.randn_like(r[:,:,:1])
    for name in ("mean","dynamic"):
        co=models[name]["wr"].reshape(2,20,9,40)
        if name=="mean":assert torch.equal(co,co[:,:1].expand_as(co))
        else:assert co.double().sum(1).abs().max()<2e-5
    for method,delta in [("mean",dt),("dynamic",constant),("spatial_mean",r-r.mean((-2,-1),keepdim=True))]:
        a=readout(models[method],h,b,residual=r);v=readout(models[method],h,b,residual=r+delta)
        torch.testing.assert_close(a,v,rtol=2e-4,atol=5e-6)

def test_equivalent_coordinate_identity(example):
    h,b,r,_,old=example
    ck=previous("dipred");wh,wb,wr,c=[t.cuda() for t in physical_weights(ck)]
    from .common import conv
    apply=lambda x,w:conv(x.double().flatten(1,2),w)
    direct=apply(h,wh+wr)+apply(b,wb)-apply(old,wr)+c[None,:,None,None]
    expected=sum(components(h,b,h.double()-old.double(),(wh,wb,wr,c)))
    torch.testing.assert_close(direct.reshape_as(b),expected,rtol=1e-9,atol=1e-12)

def test_recreated_reference_fields_match_historical_archive():
    import h5py
    import numpy as np
    import pandas as pd
    from .common import CACHE,RAW,PRIOR,rows,field,predictor,layout,WORK
    from .references import reference_models
    from .evaluate import reference_labels
    from research.cross_backbone_residual.evaluate import Stream,predict_group
    back="dipred";role="dev";group=rows(role)[:6];net=predictor(back)
    labels=reference_labels();models=reference_models(back);streams=[]
    for r in group:
        start,_=layout(role,r)
        with h5py.File(RAW/r["file"]) as f:h=field(f,start)[None].cuda()
        streams.append(Stream(h,r["file"],net,models))
    receipts=pd.read_csv(PRIOR/f"issues-{role}-{back}.csv.gz").set_index(["file","window"])
    for j in (0,1):
        fields=predict_group(streams)
        for i,st in enumerate(streams):
            path=CACHE/"issued"/role/back/(st.file+".npy")
            if path.is_file():
                names=receipts.loc[(st.file,j+1),"methods"].split()
            else:
                path=WORK/"references"/role/back/(st.file+".npy");names=list(labels.values())
            expected=np.load(path,mmap_mode="r")
            for label in labels.values():
                np.testing.assert_array_equal(fields[label][i].cpu().numpy(),expected[j,names.index(label)])
            with h5py.File(RAW/st.file) as f:st.reveal(field(f,start+(j+1)*20)[None].cuda())
