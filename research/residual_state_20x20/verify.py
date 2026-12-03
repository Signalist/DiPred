import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image

from state_data import HERE, OUT, UNIT, CHECKPOINT, PROTOCOL, Native, acquire, dump, file_hash, pack, unpack
from fit_state import device, load_split, normalize, path, restored
from spatial_state import network
from state_forecast import Forecaster
from error_transfer.single_window_residual import load_one, predict_cached
from error_transfer.single_window_stage_linear_release import LinearStageRelease

def parameters(model):
    return sum(v.numel() for v in model.parameters())

def timed(fn):
    for _ in range(6):
        fn()
    torch.cuda.synchronize()
    times=[]
    for _ in range(31):
        start=time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append((time.perf_counter()-start)*1000)
    return np.median(times),np.percentile(times,90)

@torch.inference_mode()
def main():
    device()
    cache=load_split('source_selection')
    engine=Forecaster()
    native,base,stats=engine.native,engine.direct,engine.stats
    feat=normalize(cache,stats)[:4]
    x=cache['x'][:4].cuda()
    y=cache['y'][:4].cuda()
    b=cache['b'][:4].cuda()
    oracle=pack((y-b)/UNIT)
    torch.testing.assert_close(unpack(oracle)*UNIT+b,y,rtol=0.,atol=1.e-7)
    simple=load_one('simple',42)
    simple_fit=restored('simple_fit',42)
    linear=LinearStageRelease()
    rows=[]
    audits=[]
    def measure(arm,fn,ct,train,correction=None):
        median,p90=timed(fn)
        standalone=timed(correction)[0] if correction is not None else None
        rows.append(dict(arm=arm,backbone_parameters=parameters(native.net),corrector_parameters=ct,
                         jointly_trainable_in_last_fit=train,trajectory_per_sample=1,denoises_per_sample=4,
                         end_to_end_batch1_median_ms=median,end_to_end_p90_ms=p90,
                         cached_head_median_ms=standalone))
    xx=x[:1].contiguous()
    measure('native',lambda:native(xx),0,0)
    measure('simple_archive',lambda:predict_cached(simple,native,xx,native(xx)),parameters(simple),0)
    def fit_simple_live():
        raw=native(xx)
        # Original four-channel SimpleRes has no stage input.
        return raw+UNIT*simple_fit.encoder((xx-native.mean)/native.std,(raw-native.mean)/native.std)
    measure('simple_fit',fit_simple_live,parameters(simple_fit),parameters(simple_fit))
    check=cache['b'][:4].cuda()+UNIT*simple_fit.encoder((x-native.mean)/native.std,(b-native.mean)/native.std)
    torch.testing.assert_close(check,b+UNIT*unpack(simple_fit(feat)[0]),atol=2.e-7,rtol=0.)
    measure('linear',lambda:linear.forecast(native,xx),parameters(linear.prior)+linear.weight.numel(),0)
    feat1=feat[:1]
    for arm in ('direct','fir','k1','k4','removed','k1_detach','k4_detach','fir_center','k1_center'):
        m=None if arm=='direct' else restored(arm,42)
        engine.branch=m
        live,calls=engine(x)
        d=base(feat)[0]
        cached=b+UNIT*unpack(d)
        if m is not None:
            addition,z,f=m(feat)
            cached=cached+UNIT*unpack(addition)
            blank=network(arm).cuda()(feat)[0].abs().max().item()
            assert blank==0.
            gradrow=pd.read_csv(OUT/f'train_{arm}_42.csv').iloc[2]
            assert gradrow.encoder_grad>0 and gradrow.state_update_grad>0
            decoded_zeros=m.output(torch.zeros_like(torch.cat((f,z),-1)))
            zero_state=m.output(torch.cat((f,torch.zeros_like(z)),-1))
            target=oracle-d
            def lead_mse(pred):
                return ((pred[:,0]-target[:,0]).square().mean()*UNIT**2).item()
            audits.append(dict(arm=arm,initial_absmax=blank,trained_zero_feature_and_state_rms=decoded_zeros.square().mean().sqrt().item(),
                real_feature_zero_state_first_mse=lead_mse(zero_state),real_feature_real_state_first_mse=lead_mse(addition),
                frozen_direct_first_mse=lead_mse(torch.zeros_like(addition)),encoder_grad_step3=gradrow.encoder_grad,
                transition_grad_step3=gradrow.state_update_grad))
        assert calls==16
        torch.testing.assert_close(live,cached,atol=2.e-7,rtol=0.)
        audit=dict(arm=arm,replay_linf=(live-cached).abs().max().item(),calls=calls)
        audits.append(audit)
        def head():
            estimate=base(feat1)[0]
            if m is not None:
                estimate=estimate+m(feat1)[0]
            return unpack(estimate)
        count=0 if m is None else parameters(m)
        measure(arm,lambda:engine(xx),parameters(base)+count,count or parameters(base),head)
    for f in OUT.glob('*.png'):
        w,h=Image.open(f).size
        assert w*2==h*5
    raw=pd.read_csv(OUT/'lead_raw.csv.gz')
    assert (raw.groupby(['arm','split','seed','file','origin']).lead.nunique()==20).all()
    pd.DataFrame(rows).to_csv(OUT/'cost.csv',index=False)
    dump(OUT/'checks.json',dict(replays=audits,torch=torch.__version__,gpu=torch.cuda.get_device_name(),
        python=platform.python_version(),backbone=file_hash(CHECKPOINT),protocol=file_hash(PROTOCOL),
        weights={p.name:file_hash(p) for p in sorted((HERE/'weights').glob('*.pt'))},
        code={p.name:file_hash(p) for p in sorted(HERE.glob('*.py'))}))
if __name__=='__main__':
    main()

