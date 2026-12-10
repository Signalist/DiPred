import numpy as np
import torch
import matplotlib.pyplot as plt
from rollout200 import inputs
from forecast import Forecast
from geometry import ROOT,dump

@torch.inference_mode()
def main():
    rows,arr=inputs('source_selection')
    hist=arr[:1,:,:20].cuda()
    future=arr[:1,:,20:].cuda()
    out={a:Forecast(a,42)(hist,10) for a in ('native','direct','shift')}
    fig,axs=plt.subplots(3,4,figsize=(12,5.8),layout='constrained')
    centered=future-hist.mean(2,keepdim=True)
    ts=[19,99,199]
    color=max(centered[0,0,ts].abs().max().item(),max((v-future)[0,0,ts].abs().max().item() for v in out.values()))
    info={}
    for j,t in enumerate(ts):
        fields=[('Measured fluctuation',centered),*[(a+' error',v-future) for a,v in out.items()]]
        for ax,(name,val) in zip(axs[j],fields):
            pic=ax.imshow(val[0,0,t].cpu().numpy(),origin='lower',cmap='RdBu_r',vmin=-color,vmax=color)
            ax.set_title(name if not j else '',fontsize=10)
            ax.set_xticks([]);ax.set_yticks([])
        axs[j,0].set_ylabel(f'Frame {t+1}')
        info[str(t+1)]={a:(v[:,:,t]-future[:,:,t]).square().mean().item() for a,v in out.items()}
    fig.colorbar(pic,ax=axs.ravel().tolist(),label='Horizontal velocity (original units)',shrink=.7)
    fig.suptitle(f"{rows[0]['file']} | origin 0 | autonomous 20 to 200")
    fig.savefig(ROOT/'rollout200/measured_case.png',dpi=150)
    dump(ROOT/'rollout200/measured_case.json',dict(origin=rows[0],mse=info,seed=42))
if __name__=='__main__':main()
