"""Cross-scale displays and two clocks for the completed revealed-label streams."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import OUT, CFG, read_json
from .analyze import geometry, meanframe


def scales():
    fig, axes=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for role, label in [('assessment','Historical development'),('external','Registered external foil')]:
        f=pd.read_csv(OUT/'open'/role/'summary.csv.gz')
        s=f[(f.panel=='full')&(f.band=='all')&(f.arm=='direct')]
        for ax,col,title in zip(axes,['gain','rho','amp'],['Physical MSE reduction (%)','Residual direction cosine','Correction / residual RMS']):
            ax.plot(s.L,s[col],marker='o',label=label)
            ax.set(xscale='log',xticks=CFG['lengths'],xticklabels=CFG['lengths'],xlabel='Forecast steps',ylabel=title)
            ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/'scale.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,5,figsize=(16,3.6),layout='constrained')
    selected=read_json(OUT/'selection.json')['lengths']
    for ax,l in zip(axes,CFG['lengths']):
        for directory,label,color in [(OUT/'A'/str(l)/'old','Old 3k','#a15d35'),
                                     (OUT/selected[str(l)]['directory'],'Selected strong','#136385')]:
            for seed in CFG['seeds']:
                rec=read_json(directory/str(seed)/'fit.json')
                c=pd.DataFrame(rec['curve'])
                ax.plot(c.epoch,c.validation*1e6,color=color,alpha=.7,
                        label=label if seed==CFG['seeds'][0] else None)
                best=rec['selected'];ax.scatter(best,1e6*rec['mse'],color=color,s=9)
        ax.set(title='L=%d'%l,xlabel='Full epochs');ax.grid(alpha=.2)
    axes[0].set_ylabel('Validation physical MSE (×10⁻⁶)')
    axes[0].legend(fontsize=8);fig.savefig(OUT/'training.png',dpi=160);plt.close(fig)


def clocks(role):
    root=OUT/'online'/role
    suffix='' if role=='assessment' else '-'+role
    r=pd.read_csv(root/'round.csv.gz')
    s=geometry(meanframe(r,['arm','L','round','physical_time']))
    s['prior_reveals']=s['round']-1
    s['prior_label_frames']=s.prior_reveals*s.L
    s['prior_updates']=s.prior_reveals*s.arm.str.endswith('A1')
    s.to_csv(OUT/('online-clocks'+suffix+'.csv'),index=False)
    c=pd.read_csv(root/'cost.csv.gz')
    c['updated']=c.arm.str.endswith('A1')
    c['revealed_frames']=c.L
    c.groupby(['file','seed','L','arm'],as_index=False).agg(issues=('k','size'),updates=('updated','sum'),revealed_frames=('revealed_frames','sum'),
            head_ms=('predict_ms','sum'),reveal_ms=('reveal_ms','sum')).to_csv(OUT/('stream-cost'+suffix+'.csv.gz'),index=False)


def frame_curves():
    pieces=[]
    root=OUT/'frame/assessment/200'
    for p in root.glob('*/*.npz'):
        info=pd.read_csv(p.parent/(p.stem+'.csv.gz'))
        v=np.load(p)['v']
        # Within each physical file average origins, then give files equal weight.
        physical=np.stack([v[info.file.eq(f)].mean(0) for f in info.file.unique()])
        arr=physical.mean((0,1))
        pieces.append(pd.DataFrame(arr,columns=['base','mse','direction','energy']).assign(
            arm='frame '+p.parent.name,seed=int(p.stem),lead=np.arange(1,201)))
    for suite,arms in [('open',['Native','direct']),('closed',['direct-issued'])]:
        a=pd.read_csv(OUT/suite/'assessment/lead.csv.gz')
        a=a[(a.panel=='full')&(a.L==200)&a.arm.isin(arms)].copy()
        pieces.append(a)
    rows=geometry(meanframe(pd.concat(pieces),['arm','lead']))
    rows.to_csv(OUT/'frame-lead.csv.gz',index=False)
    for key,units,mul in [('mse','Physical MSE (×10⁻⁶)',1e6),('gain','MSE reduction (%)',1)]:
        fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
        for arm,g in rows.groupby('arm'):
            ax.plot(g.lead,g[key]*mul,label=arm,lw=1.2)
        ax.set(xlim=(1,200),xlabel='Forecast lead (frames)',ylabel=units,title='20 observed frames to 200 issued frames')
        ax.legend(ncol=5,fontsize=8);ax.grid(alpha=.2)
        fig.savefig(OUT/('frame-200-'+key+'.png'),dpi=160);plt.close(fig)


def all_fit_curves():
    from matplotlib.backends.backend_pdf import PdfPages
    paths=sorted(OUT.rglob('fit.json'))
    with PdfPages(OUT/'all-fit-curves.pdf') as pdf:
        for i in range(0,len(paths),6):
            fig,axes=plt.subplots(3,2,figsize=(10,10),layout='constrained')
            for ax in axes.flat:ax.set_visible(False)
            for ax,p in zip(axes.flat,paths[i:i+6]):
                ax.set_visible(True)
                rec=read_json(p);curve=pd.DataFrame(rec['curve'])
                ax.plot(curve.epoch,curve.train_online_mse*1e6,label='Training, during updates')
                ax.plot(curve.epoch,curve.validation*1e6,label='Validation, after epoch')
                ax.scatter(rec['selected'],rec['mse']*1e6,s=15,color='black',label='Selected')
                ax.set(title=str(p.parent.relative_to(OUT)),xlabel='Complete epoch',ylabel='Physical MSE ×10⁶')
                ax.grid(alpha=.2);ax.legend(fontsize=7)
            pdf.savefig(fig);plt.close(fig)


if __name__=='__main__':
    scales()
    frame_curves()
    all_fit_curves()
    for role in ('assessment','external'):clocks(role)
