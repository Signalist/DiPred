"""Fixed development example with the same physical scale for each method."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from flow import RESULTS,Native,blocks,cases,fields
from score import load


def run():
    row=cases('development',[400],200)[:1]
    initial=fields(row,0,20)
    native=Native()
    pred=[]
    for kind in ['native','analogsplit','bridgeon']:
        act=load(kind,20,42)
        pred.append(torch.cat([p for _,_,_,p in blocks(native,initial,200,20,act)],2))
    target=fields(row,20,200)
    arr=[z[0,0,180:200].cpu().numpy() for z in [target]+pred]
    anomaly=[z-z.mean(axis=0,keepdims=True) for z in arr]
    vmax=np.quantile(np.abs(anomaly[0]),.99)
    fig,axes=plt.subplots(2,4,figsize=(12,4.4),constrained_layout=True)
    for j,(z,title) in enumerate(zip(anomaly,['Measured','DiPred','Point correction','Conditional path'])):
        im=axes[0,j].imshow(z[9],vmin=-vmax,vmax=vmax,cmap='RdBu_r',origin='upper',aspect='auto')
        axes[0,j].set_title(title)
        axes[1,j].imshow(z[:,16,:],vmin=-vmax,vmax=vmax,cmap='RdBu_r',origin='lower',aspect='auto',extent=[-.5,63.5,180.5,200.5])
        axes[1,j].set_xlabel('Column')
        if j:
            axes[0,j].set_yticklabels([])
            axes[1,j].set_yticklabels([])
    axes[0,0].set_ylabel('Row at lead 190')
    axes[1,0].set_ylabel('Lead at row 16')
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.84,label='u minus its 20-frame mean')
    fig.savefig(RESULTS/'figures'/'velocity_anomaly.png',dpi=150,bbox_inches='tight')


if __name__=='__main__':
    with torch.no_grad():run()
