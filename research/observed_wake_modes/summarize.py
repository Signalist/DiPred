"""Equal-trajectory aggregation and figures from the measured fields."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from driven import motion_context,SPEEDS
from transport import warp
from prepare import ROLES,CACHE
from modes import ROOT,Readout,physical
from state_data import UNIT
from fit_state import device
from driven import Driven

def file_means(frame,groups):
    return frame.groupby(['split','file']+groups,as_index=False).mean(numeric_only=True)


def run():
    win=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob('*_windows.csv.gz'))],ignore_index=True)
    traj=file_means(win,['arm','seed'])
    traj.to_csv(ROOT/'trajectory_seed.csv',index=False)
    avg=file_means(traj,['arm'])
    avg.groupby(['split','arm']).mean(numeric_only=True).to_csv(ROOT/'methods.csv')
    pairs=[]
    for role in ROLES[1:]:
        f=avg.query('split==@role')
        for metric in ['mse','mean_field','within','first','early','late','lag1','lag4','spatial_x_mse']:
            tab=f.pivot(index='file',columns='arm',values=metric)
            ids=np.random.default_rng(410).integers(len(tab),size=(5000,len(tab)))
            for arm in ('history_full','native_full','pixel_full','driven_transport','driven_mix'):
                a=tab[arm].to_numpy()
                for ref in ['native','simple','direct','pixel_full','driven_mix','driven_transport_stop','driven_transport_flip']:
                    if arm==ref:
                        continue
                    b=tab[ref].to_numpy()
                    lo,hi=np.percentile(100*(1-a[ids].mean(1)/b[ids].mean(1)),[2.5,97.5])
                    pairs.append(dict(split=role,arm=arm,ref=ref,metric=metric,gain=100*(1-a.mean()/b.mean()),
                                      lo=lo,hi=hi,better=int((a<b).sum()),n=len(tab)))
    pd.DataFrame(pairs).to_csv(ROOT/'paired.csv',index=False)
    f=pd.concat([pd.read_csv(p) for p in sorted(ROOT.glob('*_frames.csv.gz'))])
    leads=file_means(f,['arm','lead']).groupby(['split','arm','lead']).mean(numeric_only=True)
    leads.to_csv(ROOT/'leads.csv')
    for role in ROLES[1:]:
        d=leads.loc[role].mse.unstack(0)
        for name in ('mse','reduction'):
            fig,ax=plt.subplots(figsize=(10,4))
            for a in ('native','simple','direct','history_full','pixel_full','driven_transport','driven_mix'):
                val=d[a] if name=='mse' else 100*(1-d[a]/d.native)
                ax.plot(d.index,val,'o-',ms=2,lw=1,label=a)
            ax.set(title=role,xlabel='Forecast frame',ylabel='Physical MSE' if name=='mse' else 'MSE reduction vs native (%)')
            ax.legend(ncol=4,fontsize=8)
            fig.tight_layout()
            fig.savefig(ROOT/f'{role}_{name}.png',dpi=150)
            plt.close(fig)
    for name,groups in [('oracle',['rank','base','basis']),('renewal',['base','basis']),
                        ('transport',['lag','source','speed']),('reissue',['base'])]:
        all_files=sorted(ROOT.glob(name+'_*.csv.gz'))
        df=pd.concat([pd.read_csv(p) for p in all_files])
        if name=='renewal':
            df=df[df.lead>=12]
        metrics=file_means(df,groups)
        metrics.to_csv(ROOT/f'{name}_trajectory.csv',index=False)
        metrics.groupby(['split']+groups).mean(numeric_only=True).to_csv(ROOT/f'{name}_means.csv')
    for name,groups in [('probe',['base','mode']),('speed_probe',['rule']),('carrier_scores',['state','target','policy'])]:
        df=pd.read_csv(ROOT/(name+'.csv.gz'))
        metrics=file_means(df,groups)
        metrics.groupby(['split']+groups).mean(numeric_only=True).to_csv(ROOT/(name+'_means.csv'))
        if name=='probe':
            g=df.query("mode=='full'").groupby(['split','file','base','upper_history_energy']).agg(
                windows=('origin','nunique'),mse=('mse','mean'),oracle=('oracle','mean'),
                alignment=('alignment','mean'),energy=('energy','mean')).reset_index()
            g.to_csv(ROOT/'probe_visibility.csv',index=False)

@torch.inference_mode()
def example():
    device()
    data=torch.load(CACHE/'source_selection.pt')
    row=data['rows'][0]
    assert row['origin']==0
    px=data['pixel_features'][:1].cuda()
    ck=torch.load(ROOT/'pixel_full_42.pt')
    m=Readout().cuda();m.load_state_dict(ck['model'])
    src=physical(m(px/ck['scale']),None)
    g=torch.load(ROOT/'driven_transport_42.pt')
    net=Driven().cuda();net.load_state_dict(g['model'])
    context=motion_context(px)
    pred=net(src,(context-g['mu'])/g['sd'],'transport')
    err=(data['truth'][:1]-data['direct'][:1]).cuda()
    t=15
    speed=SPEEDS[int(context[0,:8].argmax())]
    prev=err[:,:,t-7:t-3].transpose(1,2)
    age=torch.arange(7,3,-1,device='cuda')[None]
    coeff=pd.read_csv(ROOT/'carrier_coefficients.csv').query("state=='true_previous' and policy=='history_speed' and target=='after_direct'").iloc[0]
    w=torch.tensor([coeff['lag'+str(n)] for n in (7,6,5,4)],device='cuda',dtype=err.dtype)[None,:,None,None,None]
    previous=(w*warp(prev,speed*age)).sum(1)
    reverse=(w*warp(prev,-speed*age)).sum(1)
    fields=[('Measured residual after Native',(data['truth']-data['native'])[0,0,t]),
            ('Measured residual after Direct',err[0,0,t]),('Learned increment on Direct',pred[0,0,t]),
            ('Actual lag-4 residual (offline)',prev[0,-1,0]),('True history transported (offline)',previous[0,0]),
            ('Reversed motion (intervention)',reverse[0,0])]
    limit=max(float(v.abs().max()) for _,v in fields)
    fig,axes=plt.subplots(2,3,figsize=(12,5.3),layout='constrained')
    for ax,(title,value) in zip(axes.flat,fields):
        im=ax.imshow(value.cpu(),origin='upper',cmap='viridis',vmin=-limit,vmax=limit,interpolation='nearest')
        ax.set_title(title,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    fig.colorbar(im,ax=axes.ravel().tolist(),shrink=.75,label='Signed streamwise velocity')
    fig.suptitle(f"{row['file']} · origin 0 · lead 16 · observed motion {speed:g} grid cells/frame")
    fig.savefig(ROOT/'measured_carrier.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    run()
    example()
