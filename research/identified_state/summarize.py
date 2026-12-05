"""Report diagnostics using equal weights per seed, then trajectory, then cohort."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .core import *


def main():
    dest=OUT/'analysis'
    part=pd.read_csv(dest/'issue-channel-band.csv.gz')
    full=part[part.band=='all'].groupby(['cohort','file','arm','seed','k']).mse.mean()
    data=pd.concat([pd.read_csv(OUT/('oracle-'+r+'.csv.gz')) for r in ('fit','selection')+ROLES])
    data=data.merge(full.rename('issued').reset_index(),how='left',validate='one_to_one')
    data['legal_f64']=data.legal
    assert data.issued.isna().equals(data.role.isin(['fit','selection']))
    data['legal']=data.issued.fillna(data.legal)
    oracle=[]
    for stage,q in [('full',data),('post',data[data.k>0])]:
        a=q.groupby(['cohort','arm','file'])[['base','legal','legal_f64','oracle','support_fit']].mean().groupby(['cohort','arm']).mean()
        for col in ('legal','oracle','support_fit'):a[col+'_gain']=100*(1-a[col]/a.base)
        oracle.append(a.assign(stage=stage))
    pd.concat(oracle).to_csv(dest/'oracle-summary.csv')
    assert len(part)==224640 and len(part.drop_duplicates(['cohort','file','arm','seed','k','ch','band']))==len(part)
    v=part[part.band=='all']
    arm=v.groupby(['cohort','arm','ch','file'])[PARTS+SPEC].mean().groupby(['cohort','arm','ch']).mean()
    arm.to_csv(dest/'channel-components.csv')
    f=arm.reset_index().groupby(['cohort','arm']).mean(numeric_only=True)
    f['mean_share_of_net']=f.net_mean/(f.net_mean+f.net_var)
    f['truth_step_alignment']=f.motion_dot/(f.motion_truth*f.motion_pred).pow(.5)
    f.to_csv(dest/'physical-summary.csv')
    rows=[]
    for receipt in (OUT/'fits').glob('*/*/fit.json'):
        rec=w.read_json(receipt)
        for epoch in rec['curve']:
            rows.append(dict(arm=rec['arm'],rank=rec['rank'],seed=rec['seed'],map=rec['base'],chosen=rec['selected'],**epoch))
    curves=pd.DataFrame(rows);curves.to_csv(dest/'epochs.csv.gz',index=False)
    fig,ax=plt.subplots(1,2,figsize=(12,4));fig.subplots_adjust(wspace=.29,top=.82)
    for (name,rank),q in curves.groupby(['arm','rank']):
        lab=f'{name}, r={rank}'
        val=q.groupby('epoch').mean(numeric_only=True)
        line=ax[0].plot(val.index,100*(1-val.validation/val['map']),lw=1.5,label=lab)[0]
        ax[1].plot(val.index[1:],val.train.iloc[1:],lw=1.5,color=line.get_color())
    ax[0].set(xlabel='Epoch',ylabel='Validation gain vs map (%)');ax[1].set(xlabel='Epoch',ylabel='Training objective (physical MSE)')
    ax[0].axhline(0,color='black',lw=.6);fig.legend(*ax[0].get_legend_handles_labels(),loc='upper center',ncol=5,fontsize=9)
    fig.savefig(dest/'training.png',dpi=140);plt.close(fig)
    lead=pd.read_csv(dest/'lead.csv.gz')
    for cohort,q in lead.groupby('cohort'):
        a=q.pivot(index='lead',columns='arm',values='mse');assert a.shape==(200,26)
        fig,ax=plt.subplots(figsize=(10,4));fig.subplots_adjust(left=.10,bottom=.15,right=.98,top=.88)
        for method in ('cross','cosa','linear','grid','adamQuad64'):
            ax.plot(a.index,100*(1-a[method]/a['map']),label=method,lw=1.3)
        ax.axhline(0,color='black',lw=.6);ax.legend(ncol=5,fontsize=8)
        ax.set(xlim=(1,200),xlabel='Target lead (frames)',ylabel='MSE reduction vs map (%)',title=cohort.replace('_',' '))
        fig.savefig(dest/(cohort+'-calibration.png'),dpi=140);plt.close(fig)


if __name__=='__main__':main()
