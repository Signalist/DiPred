"""Paired whole-trajectory intervals and physical error curves for long rollout training."""
from .data import OUT as d,PRIMARY
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def main():
    f=pd.read_csv(d/'rollout-trained-files.csv');pairs=[];rng=np.random.default_rng(2419)
    for (k,r),v in f.groupby(['back','role']):
     x=v.pivot(index='file',columns='method',values='mse');ix=rng.integers(len(x),size=(5000,len(x)))
     for model,ref in [('feedback','raw'),('output_only','raw'),('feedback','output_only')]:
      m=x[model].to_numpy();base=x[ref].to_numpy()
      lo,hi=np.quantile(100*(1-m[ix].mean(1)/base[ix].mean(1)),[.025,.975])
      pairs.append(dict(back=k,role=r,method=model,reference=ref,gain=100*(1-m.mean()/base.mean()),lo=lo,hi=hi,wins=int((m<base).sum()),files=len(x)))
    p=pd.DataFrame(pairs);p.to_csv(d/'rollout-trained-paired.csv',index=False)
    g=pd.read_csv(d/"rollout-blocks.csv")
    trained_blocks=pd.read_csv(d/"rollout-trained-blocks.csv")
    fig,axes=plt.subplots(1,3,figsize=(12.5,3.7),constrained_layout=True)
    for ax,k in zip(axes,PRIMARY):
     for v,mode,name in [(g,'raw','raw'),(g,'feedback','20-frame training, feedback'),(trained_blocks,'output_only','rollout training, output only'),(trained_blocks,'feedback','rollout training, feedback')]:
      v=v.query("role=='test' and back==@k and method==@mode")
      if 'stride' in v:v=v[v.stride==20]
      ax.plot(v.block*20,v.mse*1e6,label=name,marker='.')
     ax.set_title(k);ax.set_xlabel('End lead of 20-frame block')
    axes[0].set_ylabel('Test MSE × 1e6');axes[0].legend(fontsize=7)
    fig.savefig(d/'rollout-training.png',dpi=145);plt.close(fig)

if __name__=="__main__":main()
