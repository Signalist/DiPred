from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(R/(name+'.csv.gz'))

def summary():
    g=read('gaussian_windows')
    g['vs']=g.filter(like='vs_').mean(axis=1)
    native=read('native_windows')
    native['vs']=native.filter(like='vs_').mean(axis=1)
    native['arm']=native.arm+'_'+native.members.astype(str)
    new=read('region_windows')
    joined=pd.concat([g,new,native.assign(refit='all')],ignore_index=True)
    metrics=[k for k in joined if k not in ['file','origin','split','arm','members','refit','re']]
    f=joined.groupby(['refit','split','arm','file','re'])[metrics].mean().reset_index()
    f.to_csv(R/'prob_trajectory.csv.gz',index=False)
    f.groupby(['refit','split','arm'])[metrics].mean().to_csv(R/'prob_summary.csv')
    m=read('member_windows')
    m.groupby(['split','arm','members','file']).mean(numeric_only=True).groupby(['split','arm','members']).mean().to_csv(R/'member_sensitivity.csv')
    d=read('point')
    idx=['split','arm','file','origin','lead']
    a=d.groupby(idx)[['base','net','dot','power']].sum()
    a['mse']=a.base-a.net
    a['centered']=d.groupby(idx).full_centered_mse.first()
    a.groupby(['split','arm','file','lead']).mean().groupby(['split','arm','lead']).mean().to_csv(R/'point_leads.csv')
    old=pd.read_csv(R.parent/'reference_error_states'/'windows.csv.gz')
    old=old[old.arm.isin(['simple','strong','linear','native'])]
    p=pd.concat([a.groupby(['split','arm','file']).mean().reset_index(),old.groupby(['split','arm','file'])[['mse']].mean().reset_index()])
    p.groupby(['split','arm']).mean(numeric_only=True).to_csv(R/'point_summary.csv')
    contrasts=[]
    def paired(frame,col,pairs):
        for split,grp in frame.groupby('split'):
            mat=grp.pivot(index='file',columns='arm',values=col)
            idx=np.random.default_rng(2601).integers(len(mat),size=(5000,len(mat)))
            for arm,ref in pairs:
                x,y=mat[arm].to_numpy(),mat[ref].to_numpy()
                if np.isnan(x+y).any():continue
                gains=100*(1-x[idx].mean(1)/y[idx].mean(1))
                lo,hi=np.quantile(gains,[.025,.975])
                contrasts.append(dict(metric=col,split=split,arm=arm,reference=ref,pct=100*(1-x.mean()/y.mean()),lo=lo,hi=hi,wins=(x<y).sum(),n=len(x)))
    for metric in ['reg_crps','reg_pin95','vs']:
        paired(f[f.refit=='all'],metric,[('joint',r) for r in ['independent','separable','regional_scalar','native_random_32']]+[('separable','independent'),('regional_scalar','independent'),('coherence','regional_scalar'),('coherence','amplitude')])
    paired(p,'mse',[('difference',r) for r in ['strong','unrestricted','simple','native']])
    pd.DataFrame(contrasts).to_csv(R/'paired.csv',index=False)
    structure=read('structure_windows')
    structure.groupby(['split','arm','file']).mean(numeric_only=True).groupby(['split','arm']).mean().to_csv(R/'structure_summary.csv')
    case(f,g)
def case(f,g):
    c=np.load(R/'case.npz')
    row=g[(g.arm=='joint')&(g.split=='source_selection')&(g.refit=='all')].iloc[0]
    sub=g.query('file==@row.file and origin==@row.origin and refit=="all"')
    sub.to_csv(R/'case_scores.csv',index=False)
    fig,axes=plt.subplots(1,3,figsize=(12,3.4),constrained_layout=True)
    obs=c['truth'][0,19];sample=c['sample'][0,19];sigma=c['sigma'][0,19]
    lim=np.max(np.abs([obs,sample]))
    for ax,img,title in zip(axes,[obs,sample,sigma],['Realized residual','One joint draw','Conditional standard deviation']):
        scale={'vmin':-lim,'vmax':lim,'cmap':'RdBu_r'} if ax!=axes[-1] else {'vmin':0,'cmap':'viridis'}
        im=ax.imshow(img,**scale)
        ax.add_patch(plt.Rectangle((27.5,11.5),8,8,fill=False,color='k',lw=1))
        ax.set(title=title,xticks=[],yticks=[])
        fig.colorbar(im,ax=ax,shrink=.72)
    fig.suptitle(f"{row.file}, origin {row.origin} | u, lead 20 | scored region marked")
    fig.savefig(R/'case.png',dpi=150)
    plt.close(fig)
if __name__=='__main__':summary()
