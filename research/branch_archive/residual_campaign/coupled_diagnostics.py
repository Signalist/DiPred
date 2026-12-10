"""Locate exact-likelihood loss / region score conflict on source files, with frozen last checkpoints."""
import json
import numpy as np
import pandas as pd
import torch
from fit_state import device
from fit_transport import prepare
from coupled_model import CoupledGenerator, MixedPrior, ROOT
from queries import ROOT as OLD, query
from scoring import empirical_crps


@torch.inference_mode()
def main():
    device()
    prior=MixedPrior()
    z,s,target,rows=prepare('source_selection',prior.law)
    unit=torch.load(OLD/'audit_scalar.pt',map_location='cuda')['query_unit']
    rec=[]
    nets={}
    for arm in ('haar','pixels'):
        net=CoupledGenerator(arm).cuda().eval()
        net.load_state_dict(torch.load(ROOT/f'coupled_{arm}_42_last.pt')['weights'])
        nets[arm]=net
    for j in range(0,len(z),2):
        ix=slice(j,j+2)
        eps=prior.sample(s[ix],64,torch.Generator(device='cuda').manual_seed(15004+j))
        truth=s[ix]*target[ix]
        qt=query(truth)
        for arm in ('mixed','haar','pixels'):
            d=eps if arm=='mixed' else nets[arm].sample(z[ix],s[ix],eps)
            # For mean attribution use a separate 128-member common MC draw (no targets).
            alt=prior.sample(s[ix],128,torch.Generator(device='cuda').manual_seed(82503+j))
            loc=(alt if arm=='mixed' else nets[arm].sample(z[ix],s[ix],alt)).mean(0)
            for variant,field in [('raw',d),('location_removed',d-loc)]:
                q=query(field[:32])
                ncrps=empirical_crps(q,qt)/unit
                qmean=q.mean(0)/unit
                qstd=q.std(0)/unit
                rmse=(qmean-qt/unit).square()
                cov=qmean*(qt/unit)
                for n,meta in enumerate(rows[ix]):
                    for k in range(6):
                        rec.append(dict(split='source_selection',**meta,arm=arm,variant=variant,query=k+1,
                            crps=ncrps[n,k].item(),pred_m2=qmean[n,k].square().item(),pred_target=cov[n,k].item(),
                            mse=rmse[n,k].item(),variance=qstd[n,k].square().item(),truth2=(qt[n,k]/unit[k]).square().item()))
    t=pd.DataFrame(rec)
    t.to_csv(ROOT/'coupled_last_diagnostic_windows.csv.gz',index=False)
    cols=['crps','pred_m2','pred_target','mse','variance','truth2']
    t.groupby(['arm','variant','query','file'])[cols].mean().groupby(['arm','variant','query']).mean().to_csv(ROOT/'coupled_last_diagnostics.csv')
    # Verify inverse likelihood eigenbasis against explicit covariance matrix action.
    a=torch.randn(2,64,1280,device='cuda',dtype=torch.float64)
    op=.5*(prior.law.cy.double()@a@prior.law.tx.double()+a)
    l,r=prior.left.double(),prior.right.double()
    approx=l@((l.T@a@r)*prior.lam.double())@r.T
    err=((approx-op).norm()/op.norm()).item()
    assert err<1e-5
    (ROOT/'coupled_prior_operator.json').write_text(json.dumps({'cov_operator_relative_error':err},indent=2))


if __name__=='__main__':main()
