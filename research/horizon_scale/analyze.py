"""Equal trajectory weights for MSE ratios, direction geometry and fixed-seed intervals."""
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import OUT,CFG,CACHE,files,read_json

VAL=['base','mse','direction','energy']
BANDS=[(1,20),(21,40),(41,100),(101,200),(201,600)]


def geometry(t):
    t=t.copy()
    t['net']=t.base-t.mse
    t['gain']=100*t.net/t.base
    t['residual_rms']=np.sqrt(t.base);t['update_rms']=np.sqrt(t.energy)
    t['amp']=np.sqrt(t.energy/t.base)
    t['rho']=t.direction/(2*np.sqrt(t.energy*t.base)).where(t.energy>0)
    t['rho2']=t.rho**2
    np.testing.assert_allclose(t.gain.fillna(0)/100,(2*t.amp*t.rho.fillna(0)-t.amp**2).fillna(0),atol=2e-10)
    return t


def pairs(tr,refs):
    vals=tr.groupby(['file','arm']).mse.mean().unstack()
    assert not vals.isna().any().any()
    ids=np.random.default_rng(731).integers(len(vals),size=(5000,len(vals)))
    out=[]
    for a in vals:
        for b in refs:
            if b not in vals or a==b:continue
            x,y=vals[a].to_numpy(),vals[b].to_numpy()
            dist=100*(1-x[ids].mean(1)/y[ids].mean(1))
            out.append(dict(arm=a,ref=b,gain=100*(1-x.mean()/y.mean()),lo=np.quantile(dist,.025),hi=np.quantile(dist,.975),
                            wins=int((x<y).sum()),files=len(x)))
    return out


def meanframe(t,keys):return t.groupby(keys,as_index=False)[VAL].mean()


def run(suite,role):
    root=OUT/suite/role
    totals=[];interval=[];trajectory=[];leads=[];rounds=[];channels=[];costs=[]
    lengths=CFG['lengths'] if suite!='online' else read_json(OUT/'selection.json')['C']
    for l in lengths:
        sub=root/str(l);parts=[]
        for p in sorted(sub.glob('*/*.npz')):
            v=np.load(p)['v']
            info=pd.read_csv(p.parent/(p.stem+'.csv.gz'))
            assert len(info)==len(v) and v.shape[1:]==(2,l,4) and np.isfinite(v).all()
            for leadgroup,arr in [('all',v.mean((1,2)))]+[(f'{start}-{stop}',v[:,:,start-1:stop].mean((1,2))) for start,stop in BANDS if stop<=l]:
                t=pd.DataFrame(arr,columns=VAL)
                for k in ('file','common','start','group'):t[k]=info[k].values
                if suite=='online':
                    t['round']=info.k+1;t['physical_time']=info.elapsed_time
                parts.append(t.assign(band=leadgroup,arm=p.parent.name,seed=int(p.stem)))
            for panel,mask in [('full',np.ones(len(v),bool)),('common',info.common.to_numpy())]:
                if not mask.any() or (suite=='online' and panel=='common'):continue
                byfile=np.stack([v[(info.file==f).to_numpy() & mask].mean(0) for f in info.file[mask].unique()])
                ch=byfile.mean((0,2))
                channels.append(pd.DataFrame(ch,columns=VAL).assign(channel=['u','v'],arm=p.parent.name,seed=int(p.stem),L=l,panel=panel))
                leads.append(pd.DataFrame(byfile.mean((0,1)),columns=VAL).assign(lead=np.arange(1,l+1),arm=p.parent.name,seed=int(p.stem),L=l,panel=panel))
            if suite=='online':
                cost=pd.read_csv(p.parent/(p.stem+'-cost.csv.gz'))
                costs.append(cost.assign(arm=p.parent.name,seed=int(p.stem),L=l))
        t=pd.concat(parts,ignore_index=True)
        panels=[('full',t),('common',t[t.common])] if suite!='online' else [('full',t),('post',t[t['round']>1]),('cold',t[t['round']==1])]
        if suite=='online':
            a=t[t.band=='all']
            rounds.append(meanframe(a,['arm','file','round','physical_time']).assign(L=l))
        for panel,x in panels:
            tr=meanframe(x,['arm','seed','file','group','band'])
            trajectory.append(geometry(tr).assign(L=l,panel=panel))
            avg=meanframe(meanframe(tr,['arm','file','band']),['arm','band'])
            totals.append(geometry(avg).assign(L=l,panel=panel))
            refs={'open':['Native','old','direct','old-short','direct-short'],
                  'closed':['old-issued','direct-issued','direct-inherited'],
                  'online':['Native','direct0A0','direct1A0','direct0A1','direct1A1','single1A1']}[suite]
            if suite=='closed':
                companion=tr[tr.arm=='direct-issued'].copy()
                companion['mse']=companion.base;companion.arm='Native'
                tr=pd.concat([tr,companion]);refs=refs+['Native']
            for band,g in tr.groupby('band'):
                interval.extend(dict(L=l,panel=panel,band=band,**r) for r in pairs(g,refs))
    for name,frames in [('summary',totals),('trajectory',trajectory),('lead',leads),('channel',channels),('round',rounds),('cost',costs)]:
        if not frames:continue
        t=pd.concat(frames)
        if name in ('lead','channel','round'):t=geometry(t)
        t.to_csv(root/(name+'.csv.gz'),index=False)
    pd.DataFrame(interval).to_csv(root/'paired.csv.gz',index=False)
    d=pd.concat(leads)
    figdir=root/'figures';figdir.mkdir(exist_ok=True)
    arms={'open':['Native','old','direct'],'closed':['direct-issued','direct-inherited','direct-instant','old-issued'],
          'online':['Native','direct0A0','direct1A1','single1A1','dy1A1']}[suite]
    for l in lengths:
        a=geometry(meanframe(d[(d.L==l)&(d.panel=='full')],['arm','lead']))
        for key,label in [('mse','Physical MSE (×10⁻⁶)'),('gain','Physical MSE reduction (%)')]:
            fig,ax=plt.subplots(figsize=(10,4),layout='constrained')
            for arm in arms:
                g=a[a.arm==arm]
                ax.plot(g.lead,g[key]*(1e6 if key=='mse' else 1),label=arm,lw=1.3)
            ax.set(xlim=(1,l),xlabel='Forecast lead (frames)',ylabel=label,title=f'{suite} | {role} | L={l}')
            ax.legend(ncol=4,fontsize=8);ax.grid(alpha=.2)
            fig.savefig(figdir/f'{l}-{key}.png',dpi=160);plt.close(fig)
    if suite=='online':
        t=pd.concat(rounds)
        fig,axes=plt.subplots(1,len(lengths),figsize=(14,4),layout='constrained')
        for l,ax in zip(lengths,axes):
            a=geometry(meanframe(t[t.L==l],['arm','round']))
            for arm in arms:
                g=a[a.arm==arm];ax.plot(g['round'],g.gain,label=arm,marker='.')
            ax.set(title=f'L={l}',xlabel='Issue number',ylabel='MSE reduction (%)');ax.grid(alpha=.2)
        axes[0].legend(fontsize=7);fig.savefig(figdir/'rounds.png',dpi=160);plt.close(fig)
    print(suite,role,'scored',flush=True)


def shared():
    root=OUT/'open/assessment'
    traj=[];stats=[]
    for p in sorted((root/'600/direct').glob('*.npz')):
        z=np.load(p)['v'];meta=pd.read_csv(p.parent/(p.stem+'.csv.gz'))
        for l in CFG['lengths']:
            a=pd.DataFrame(z[:,:,:l].mean((1,2)),columns=VAL).assign(file=meta.file)
            t=meanframe(a,['file']);traj.append(t.assign(L=l,seed=int(p.stem)))
    t=geometry(pd.concat(traj));t.to_csv(OUT/'shared-prefix-trajectory.csv',index=False)
    geometry(meanframe(t,['L'])).to_csv(OUT/'shared-prefix.csv',index=False)
    # First held file/start by registration. u at lead 600, seed 42.
    p=root/'600/direct/42.csv.gz';m=pd.read_csv(p).iloc[0]
    import torch
    x,b=torch.load(CACHE/(m.file+'.pt'));k=int(m.start)//20
    z=np.memmap(CACHE/'issued/open/assessment/600/direct/42.f32',dtype='f4',mode='r',shape=(len(pd.read_csv(p)),30,2,20,32,64))
    truth=x[k+30,0,-1].numpy();base=b[k][-1,0,-1].numpy();pred=z[0,-1,0,-1]
    fig,axes=plt.subplots(2,2,figsize=(10,5),layout='constrained')
    err=truth-base;update=pred-base
    for ax,v,title in zip(axes.flat,[truth,base,err,update],['Measured u','Native u','True residual','Predicted correction']):
        lim=max(abs(err).max(),abs(update).max())
        opts=dict(vmin=-lim,vmax=lim,cmap='RdBu_r') if title in ('True residual','Predicted correction') else dict(vmin=min(truth.min(),base.min()),vmax=max(truth.max(),base.max()))
        im=ax.imshow(v,**opts);ax.set_title(title);ax.axis('off');fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle(f'{m.file} | origin {m.start} | lead 600')
    fig.savefig(OUT/'field.png',dpi=160);plt.close(fig)


if __name__=='__main__':
    if sys.argv[1]=='shared':shared()
    else:run(sys.argv[1],sys.argv[2])
