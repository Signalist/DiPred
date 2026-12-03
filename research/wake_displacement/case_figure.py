import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from geometry import ROOT,panel,baselines,correction,dump
from signals import summarize,design,Head

@torch.no_grad()
def main():
    p=panel('source_selection',baselines())
    seed=42
    stats=torch.load(ROOT/'method/stats.pt')
    x=design(summarize(p['f'][:1]),'full')
    net=Head(x.shape[-1]).cuda()
    net.load_state_dict(torch.load(ROOT/'method/shift_42.pt')['model'])
    q=net((x-stats['mu'])/stats['scale'])
    field=p['field'][:1]
    oracle=torch.load(ROOT/'oracle_source_selection.pt')['b_shift'][:1].cuda()
    raw=p['b'][:1]
    y=p['y'][:1]
    direct=p['direct'][:1]
    pred=direct+correction(field,q,'shift')
    reverse=direct+correction(field,-q,'shift')
    opt=raw+correction(field,oracle,'shift')
    data=[('Measured future minus Native',y-raw),('Direct neural correction',direct-raw),
          ('Neural correction with shift',pred-raw),('Oracle shift correction',opt-raw),
          ('Oracle remaining error',y-opt),('Intervention: reverse learned shift',reverse-raw)]
    lead=10
    images=[v[0,0,lead-1].cpu().numpy() for _,v in data]
    lim=max(np.max(np.abs(v)) for v in images)
    fig,axes=plt.subplots(2,3,figsize=(12,5),layout='constrained')
    for ax,(title,_),img in zip(axes.ravel(),data,images):
        shown=ax.imshow(img,cmap='RdBu_r',vmin=-lim,vmax=lim,origin='lower',interpolation='nearest')
        ax.axvline(31.5,color='gray',lw=.5)
        ax.axhline(15.5,color='gray',lw=.5)
        ax.set_title(title,fontsize=10)
        ax.set_xticks([0,31,63]);ax.set_yticks([0,15,31])
    fig.colorbar(shown,ax=axes.ravel().tolist(),shrink=.75,label='Horizontal velocity (original units)')
    row=p['rows'][0]
    fig.suptitle(f"{row['file']} | origin {row['origin']} | forecast frame {lead}")
    fig.savefig(ROOT/'measured_case.png',dpi=160)
    pixel=lambda a:(a[0,:,lead-1]-y[0,:,lead-1]).square().mean().item()
    dump(ROOT/'measured_case.json',dict(case=row,lead=lead,seed=seed,oracle_xy_grid_pixels=(2*oracle[0,lead-1]).tolist(),
        predicted_xy_grid_pixels=(2*q[0,lead-1]).tolist(),case_mse={a:pixel(v) for a,v in [
        ('native',raw),('direct',direct),('shift',pred),('oracle',opt),('reverse',reverse)]}))
if __name__=='__main__':main()
