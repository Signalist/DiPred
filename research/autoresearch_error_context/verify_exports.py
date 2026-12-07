"""Compare the independent CLI outputs and the repeated all-file fit."""
import hashlib
import numpy as np
import pandas as pd
import torch
from registry import ROOT,CACHE,read,save
from data import batches
from models.routing import forecast
from scores import queries
from predict_prefix import Predictor
from risk import members
from assess import load_law

@torch.inference_mode()
def run():
    z,_=next(iter(batches('fresh')))
    candidate=torch.load(ROOT/'runs/P07/model.pt',map_location='cpu')
    batch=forecast(z,candidate).cpu().numpy()
    got=np.load(CACHE/'cli_mask_batch.npy')
    np.testing.assert_allclose(batch,got,rtol=2e-5,atol=1e-6)
    single=np.load(CACHE/'cli_mask.npy')[0]
    # The isolated input is compared to the same frozen formulation at batch one.
    x=z['x'][:1].cuda()
    net=Predictor('affine_signed')
    p=net.engine.full(x,*net.engine.bv(x))
    support=net.engine.support(x)
    m=forecast(dict(x=x,p=p,support=support),candidate)[0].cpu().numpy()
    np.testing.assert_allclose(single,m,rtol=2e-5,atol=1e-6)
    packet=np.load(CACHE/'cli_risk.npz');q=packet['queries']
    law=load_law(CACHE/'risk_fit.pt')
    mu=forecast(dict(x=x,p=p,support=support),net.model)
    direct=members(x,support,p['ridge'],mu,law,z['rows'][0])['direct_task'][:,0].cpu().numpy()
    np.testing.assert_allclose(direct,q,rtol=2e-5,atol=1e-6)
    np.testing.assert_allclose(queries(torch.from_numpy(packet['fields'])).numpy(),q,rtol=1e-5,atol=1e-6)
    a=torch.load(ROOT/'runs/P06/model.pt',map_location='cpu')
    b=torch.load(ROOT/'runs/independent_refit/model.pt',map_location='cpu')
    delta=(a['beta']-b['beta']).abs().max().item()
    orig=read(ROOT/'runs/P06/summary.json')['mse'];new=read(ROOT/'runs/independent_refit/summary.json')['mse']
    assert abs(orig-new)<=1e-9
    save(ROOT/'runs/locked/cli_replay.json',dict(input=z['rows'][0],same_batch_export_max=float(abs(batch-got).max()),
        single_batch_export_max=float(abs(m-single).max()),single_query_export_max=float(abs(q-direct).max()),
        one_vs_two_batch_point_max=float(abs(single-batch[0]).max()),mean_square_batch_effect=float(np.mean((single-batch[0])**2)),
        refit_coef_max=delta,original_source_MSE=orig,repeated_source_MSE=new))
if __name__=='__main__':run()
