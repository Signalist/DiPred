"""Check the observed-history-only entry point against recorded physical scores."""
import numpy as np
import pandas as pd
import torch
from research.residual_mechanism.long_data import load
from research.residual_mechanism.predict import predict
from research.structured_residual.core import Native
from .score import network
from .train import DEVICE,OUT,setup,save_json


@torch.inference_mode()
def run():
    (h,_,y),cases=load('assessment')
    native=Native(device=DEVICE)
    head=network('cross',42,'Response-physical')
    h,y=h[:4].to(DEVICE),y[:4].to(DEVICE)
    metrics=pd.read_csv(OUT/'long/assessment-raw.csv.gz')
    record={}
    for feedback,route in [(True,'closed'),(False,'open')]:
        calls=native.calls
        z=predict(h,native,head,200,20,feedback)
        assert native.calls-calls==10
        mse=(y.double()-z.double()).square().mean((-2,-1)).cpu().numpy()
        arm=metrics[(metrics.arm=='Response-physical-'+route)&(metrics.seed==42)]
        errors=[]
        for i,c in enumerate(cases[:len(h)]):
            v=arm[(arm.file==c['file'])&(arm.start==c['start'])].sort_values(['channel','lead']).mse.to_numpy().reshape(2,200)
            np.testing.assert_allclose(mse[i],v,rtol=1e-4,atol=1e-10)
            errors.append(float(abs(mse[i]-v).max()))
        record[route]=dict(calls=native.calls-calls,windows=len(h),max_abs_physical_mse_discrepancy=max(errors))
    save_json(OUT/'inference-replay.json',dict(results=record,backbone=native.provenance()))


if __name__=='__main__':
    setup()
    run()
