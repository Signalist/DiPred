"""Check the observed-only forecast entry against precomputed real-window inference."""
import json
import torch
from coupled_model import ROOT
from coupled_issue import CoupledIssue
from common import load
from fit_state import device,load_split


@torch.inference_mode()
def main():
    device()
    raw=load_split('source_selection')
    cached=load('source_selection')
    assert raw['rows']==cached['rows']
    x=raw['x'][:1].cuda()
    report={}
    for arm in ('haarscore','pixelscore'):
        m=CoupledIssue(arm)
        v,z=m.backbone._prepare(x)
        cz,cv=cached['z'][:1].cuda(),cached['base'][:1].cuda()
        s=m.prior.law.scale(cz)
        noise=m.prior.sample(s,8,torch.Generator(device=x.device).manual_seed(52))
        actual=m.sample(x,8,52)
        expected=cv+m.net.sample(cz,s,noise)
        row=dict(z_max=(z-cz).abs().max().item(),v_max=(v-cv).abs().max().item(),
                 forecast_max=(actual-expected).abs().max().item(),shape=list(actual.shape))
        if row['forecast_max']>1e-4:raise AssertionError(row)
        report[arm]=row
    (ROOT/'coupled_entry_verification.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
