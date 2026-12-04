import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from fit_state import device
from prepare import CACHE
from source_model import ROOT,Source,inputs,transported,speeds,coefficients

def read(suffix):
    return pd.concat([pd.read_csv(path) for path in sorted(ROOT.glob('*_'+suffix+'.csv.gz'))],ignore_index=True)

def files(frame,keys):
    return frame.groupby(['split','file']+keys,as_index=False).mean(numeric_only=True)

def summary():
    raw=read('windows')
    raw['model']=raw.arm+'_'+raw.action
    by=files(raw,['model','seed'])
    by.to_csv(ROOT/'trajectory_seed.csv',index=False)
    by=files(by,['model'])
    by.groupby(['split','model']).mean(numeric_only=True).to_csv(ROOT/'method_means.csv')
    pairs=[]
    for split,q in by.groupby('split'):
        for measure in ['mse','late9','eligible','within','mean_field','first','late','lag1','lag4','spatial_x_mse']:
            m=q.pivot(index='file',columns='model',values=measure)
            idx=np.random.default_rng(186).integers(len(m),size=(5000,len(m)))
            for candidate in ['current','carried','combined']:
                tag='local_'+candidate
                for ref in ['oracle_native','oracle_simple','oracle_direct','published_'+candidate,
                            'point_'+candidate,'local_current','local_stationary']:
                    if ref not in m or ref==tag:
                        continue
                    a,b=m[tag].to_numpy(),m[ref].to_numpy()
                    lo,hi=np.percentile(100*(1-a[idx].mean(1)/b[idx].mean(1)),[2.5,97.5])
                    pairs.append(dict(split=split,action=candidate,ref=ref,metric=measure,gain=100*(1-a.mean()/b.mean()),
                                  low=lo,high=hi,better=(a<b).sum(),n=len(a)))
    pd.DataFrame(pairs).to_csv(ROOT/'paired.csv',index=False)
    spatial=read('space')
    by=files(spatial[spatial.lead>=12],['arm'])
    by.to_csv(ROOT/'spatial_files.csv',index=False)
    s=by.groupby(['split','arm']).mean(numeric_only=True)
    s['coverage_pct']=100*s.oracle_covered/s.error_energy
    s.to_csv(ROOT/'spatial_means.csv')
    diag=pd.read_csv(ROOT/'sign_controls.csv.gz')
    s=files(diag[diag.lead>=12],['control']).groupby(['split','control']).mean(numeric_only=True)
    s['gain']=100*(s.alignment-s.energy)/s.mse
    s.to_csv(ROOT/'sign_means.csv')
    f=read('frames')
    f['model']=f.arm+'_'+f.action
    means=files(f,['model','lead']).groupby(['split','model','lead']).mse.mean()
    means.to_csv(ROOT/'leads.csv')
    for split,d in means.groupby(level='split'):
        table=d.droplevel(0).unstack('model')
        for metric in ['mse','vs_native']:
            fig,ax=plt.subplots(figsize=(10,4))
            for tag in ['oracle_native','oracle_simple','oracle_direct','local_current','local_carried','local_combined','point_combined']:
                v=table[tag] if metric=='mse' else 100*(1-table[tag]/table.oracle_native)
                label=tag.replace('oracle_','')
                ax.plot(table.index,v,'o-',ms=2,lw=1,label=label)
            ax.set(title=split,xlabel='Forecast frame',ylabel='Physical MSE' if metric=='mse' else 'MSE reduction vs Native (%)')
            ax.legend(ncol=4,fontsize=8)
            fig.tight_layout()
            fig.savefig(ROOT/f'{split}_{metric}.png',dpi=140)
            plt.close(fig)

@torch.inference_mode()
def figure():
    device()
    d=torch.load(CACHE/'source_selection.pt')
    px=d['pixel_features'][:1].cuda()
    error=(d['truth'][:1]-d['direct'][:1]).cuda()
    model=Source('local').cuda()
    ck=torch.load(ROOT/'local_-1_42.pt')
    model.load_state_dict(ck['model'])
    s=model(inputs(px)/ck['scale'].cuda())
    speed=speeds(px)
    fields=[('Measured residual, frame 12',error[0,0,11]),('Estimated residual, frame 12',s[0,0,11]),
            ('Measured residual, frame 16',error[0,0,15]),
            ('Transported learned sources, frame 16',transported(s,speed,coefficients())[0,0,15]),
            ('Correct source signs (offline), frame 16',transported(s.abs()*error.sign(),speed,coefficients())[0,0,15]),
            ('True sources (offline), frame 16',transported(error,speed,coefficients())[0,0,15])]
    limit=max(float(v.abs().max()) for _,v in fields)
    fig,axes=plt.subplots(2,3,figsize=(12,5),layout='constrained')
    for ax,(title,v) in zip(axes.flat,fields):
        im=ax.imshow(v.cpu(),cmap='viridis',vmin=-limit,vmax=limit,origin='upper',interpolation='nearest')
        ax.set_axis_off();ax.set_title(title,fontsize=10)
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label='Signed streamwise velocity')
    fig.suptitle(f"{d['rows'][0]['file']} · origin 0 · fixed speed {speed.item():g} cells/frame")
    fig.savefig(ROOT/'measured_source.png',dpi=160)
    plt.close(fig)

if __name__=='__main__':
    summary()
    figure()
