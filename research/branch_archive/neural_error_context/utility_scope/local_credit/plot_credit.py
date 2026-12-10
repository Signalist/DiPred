from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from local_credit_model import HERE,SCOPE
from prepare_credit import DEV
def run():
    curves=[]
    for role in DEV:
        official=pd.read_csv(SCOPE/f'{role}_point.csv.gz',usecols=['file','arm','lead','mse'])
        old=official[official.arm.isin(['fforma6','native'])].groupby(['file','arm','lead']).mse.mean().groupby(['arm','lead']).mean().unstack(0)
        a=pd.read_csv(HERE/f'{role}_predictions.csv.gz')
        names=['fforma6','native1_signed_42','native4_signed_42','extra1_signed_42','history4_signed_42']
        t=a[a.arm.isin(names)].groupby(['file','arm'])[[f't{i:02}' for i in range(1,21)]].mean().groupby('arm').mean().T
        t.index=range(1,21);t.index.name='lead'
        assert np.allclose(t.fforma6,old.fforma6,atol=5e-8,rtol=2e-5)
        t['native']=old.native
        curves.append(t.reset_index().assign(panel=role))
        labels={'fforma6':'FFORMA6','native1_signed_42':'Native direction','native4_signed_42':'Four native directions','extra1_signed_42':'Extra history direction','history4_signed_42':'Four history directions','native':'Frozen DiPred'}
        colors=['#181818','#b4314a','#de7955','#13878e','#488154','#767676']
        unit='m²/s²' if role=='seoul' else 'simulation velocity²'
        for metric,frame,ylabel in [('mse',t,f'Physical MSE ({unit})'),('vs_native',100*(1-t.div(t.native,axis=0)),'Reduction vs frozen DiPred (%)')]:
            fig,ax=plt.subplots(figsize=(10,4),dpi=140)
            for (arm,lab),col in zip(labels.items(),colors):
                ax.plot(t.index,frame[arm],label=lab,color=col,linestyle='--' if arm=='native' else '-',linewidth=1.55)
            if metric=='mse':ax.set_yscale('log')
            ax.set(xlim=(1,20),xticks=[1,4,8,12,16,20],xlabel='Forecast frame',ylabel=ylabel)
            ax.grid(alpha=.22);ax.legend(frameon=False,fontsize=7,ncol=3,loc='best');fig.tight_layout()
            fig.savefig(HERE/f'{role}_{metric}.png');plt.close(fig)
    pd.concat(curves).to_csv(HERE/'credit_curves.csv',index=False)
if __name__=='__main__':run()
