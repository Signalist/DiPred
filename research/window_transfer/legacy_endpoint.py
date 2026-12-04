"""Intervene on the legacy single IF endpoint while holding its local decoder token fixed."""
import pandas as pd
import torch
from .common import *
from research.horizon_scale.model import fields


@torch.no_grad()
def run():
    (h,b,y),ids,prev,clock=stream('assessment')
    hh,bb,mb,mr,mask,_=inputs(h,b,y,prev,clock)
    rows=[]
    for seed in SEEDS:
        m=old_model('single1',seed)
        for i,item in enumerate(ids):
            hi,bi,pi,ri,mi=(s[i:i+1] for s in (hh,bb,mb,mr,mask))
            # Full precision throughout this diagnostic; production BF16 replay is a separate file.
            z=m.encode(hi,bi,pi,ri,mi.float())
            phase=m.time(z.new_tensor([0.,0.]))
            canonical=bi+m(hi,bi,pi,ri,mi.float())
            for j in range(N):
                orig=z[:,-1]
                # Replicate the last locally available *forecast* or signed old residual block into its suffix.
                # This is an input intervention on F only, with all access to the other tensor preserved.
                cut_b=torch.cat((bi[:,:j+1],bi[:,j:j+1].expand(-1,N-j-1,-1,-1,-1,-1)),1)
                cut_r=torch.cat((ri[:,:j+1],ri[:,j:j+1].expand(-1,N-j-1,-1,-1,-1,-1)),1)
                for arm,rep in [('full',orig),('B_suffix',m.encode(hi,cut_b,pi,ri,mi.float())[:,-1]),
                                ('R_suffix',m.encode(hi,bi,pi,cut_r,mi.float())[:,-1]),
                                ('prefix_token',z[:,j])]:
                    e=m.end(rep+phase)
                    pred=bi[:,j:j+1]+.02*fields(m.out(z[:,j:j+1]+m.state(e)[:,None]))
                    if j==N-1:pred[:,:,:,-1]=canonical[:,j:j+1,:,-1]
                    if arm=='full':torch.testing.assert_close(pred,canonical[:,j:j+1],rtol=1e-5,atol=1e-7)
                    loss=float((pred.double()-y[i:i+1,j:j+1]).square().mean())
                    rows.append(dict(file=item[0],start=item[2],block=j+1,seed=seed,arm=arm,mse=loss))
    pd.DataFrame(rows).to_csv(OUT/'legacy-endpoint-suffix.csv.gz',index=False)


if __name__=='__main__':setup();run()
