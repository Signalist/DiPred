"""Probe origin reset and noisy residual conditioning without giving future labels to a denoiser."""
import pandas as pd
import torch
from .data import CFG,OUT,configure,json,pairs,records,tape
from .model import coefficients,selected
from .train import draw_noise
from .evaluate import conditions_diagnostic,save_csv

@torch.no_grad()
def fit_origin():
    configure()
    rows=[]
    for row in records('fit'):
        v=tape('fit',row);h=v['w'];b=v['b']
        for j in range(1,len(b)):
            rows.extend(dict(x,file=row['file'],window=j+1) for x in conditions_diagnostic(
                h[j:j+1],b[j-1:j],h[j+1:j+2],b[j:j+1]))
    save_csv(pd.DataFrame(rows),OUT/'origin-reset-fit.csv.gz')

@torch.no_grad()
def main():
    configure()
    if not (OUT/'origin-reset-fit.csv.gz').exists():fit_origin()
    lock=json.loads((OUT/'fixed-lock.json').read_text());data=pairs('selection')
    meta=[(r['file'],j+1) for r in records('selection') for j in range(1,30)]
    diagnostics=[]
    for seed in CFG['seeds']:
        model=selected('ts',seed);noise=draw_noise('selection',seed,0)
        for i in range(0,len(meta),8):
            sl=slice(i,i+8);h,prev,b,y=[v[sl] for v in data];nh,nf=[v[sl] for v in noise]
            k=model.input(h,prev);cond=model.conditions(h,b)
            def err(a):return a.square().flatten(1).mean(1)
            def inspect(index,s,past,variable,time,history,pred,gradient):
                a,sig=coefficients(time)
                torch.testing.assert_close(past,a*k+sig*nh)
                if index==0:torch.testing.assert_close(variable,nf,atol=0,rtol=0)
                with torch.no_grad():
                    alt=model.net(past,-variable,cond,time)[0]
                    shuffled=model.net(-past,variable,cond,time)[0]
                for j,(file,window) in enumerate(meta[sl]):
                    diagnostics.append(dict(seed=seed,file=file,window=window,step=index,time=s,
                        known_mse=float(err(history-k)[j]),future_grad_rms=float(err(gradient)[j].sqrt()),
                        history_change_reverse_future=float(err(alt-history)[j]),
                        history_change_reverse_past=float(err(shuffled-history)[j])))
            base,past=model.draw(h,prev,b,(nh,nf),lock['steps'],0,inspect=inspect)
            guided,past_g=model.draw(h,prev,b,(nh,nf),lock['steps'],lock['positive_gain'])
            for j,(file,window) in enumerate(meta[sl]):
                diagnostics.append(dict(seed=seed,file=file,window=window,step=-1,time=0,
                    known_fixed=float(err(past-(h-prev))[j]),known_guided=float(err(past_g-(h-prev))[j]),
                    future_fixed=float(err(b+base-y)[j]),future_guided=float(err(b+guided-y)[j]),
                    prediction_change=float(err(guided-base)[j])))
    save_csv(pd.DataFrame(diagnostics),OUT/'known-guidance.csv.gz')
if __name__=='__main__':
    import sys
    fit_origin() if 'fit' in sys.argv else main()
