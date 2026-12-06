"""Audit deterministic observation features and analytic physical losses on real source fields."""
import json
import torch
import pandas as pd
import numpy as np
from extract import HERE, IssuedHeads, source, build_records
from features import turnover, shuffled_order, power
from readout import estimate, risks
from fit_state import device

@torch.no_grad()
def run():
    device()
    x,z,y,rows=next(source('source_selection'))
    originals=turnover(x)
    invariant=turnover(x*2)
    assert torch.allclose(originals,invariant,rtol=2e-4,atol=2e-6)
    deterministic=shuffled_order(x)
    assert torch.equal(deterministic,torch.cat([shuffled_order(v) for v in x.split(1)]))
    shuffled_change=float((turnover(deterministic)-originals).abs().mean())
    assert shuffled_change>1e-5
    suite=IssuedHeads()
    evaluated=build_records(x,z,y,[dict(r,role='source_selection') for r in rows],suite)
    pairs=suite.from_fields(x,z)
    lock=json.loads((HERE/'readout_lock.json').read_text())
    out=[]
    for d,(n,h) in zip(evaluated,pairs):
        d['log_stride']=np.log(d.rate)
        saved=pd.read_csv(HERE/'source_selection_windows.csv.gz')
        saved=saved[saved.contrast.eq(d.contrast.iloc[0])].iloc[:len(x)]
        assert list(saved.origin)==list(d.origin) and list(saved.file)==list(d.file)
        columns=['utility','history','native_direction','fforma6','ordinary_logit']
        receipt=max(np.max(np.abs(d[k].to_numpy()-saved[k].to_numpy())) for k in columns)
        assert receipt<1e-8
        for name,model in lock['models'][d.contrast.iat[0]]['all'].items():
            coeff=estimate(model,d).clip(0,1)
            calc=risks(d,coeff)
            a=torch.tensor(coeff,device=x.device,dtype=x.dtype).view(-1,1,1,1,1)
            same=power(h+a*(n-h)-y).cpu().numpy()
            loss_error=float(np.max(np.abs(calc-same)))
            assert loss_error<1e-8
            out.append(dict(contrast=d.contrast.iat[0],arm=name,windows=len(x),physics_loss_abs_error=loss_error,
                            saved_output_abs_error=receipt,amplitude_abs_error=float((originals-invariant).abs().max()),
                            shuffled_feature_abs_difference=shuffled_change))
    pd.DataFrame(out).to_csv(HERE/'moment_audit.csv',index=False)
if __name__=='__main__':run()

