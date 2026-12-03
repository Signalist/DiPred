import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from geometry import ROOT,ROLES

def main():
    folder=ROOT/'stride'
    d=pd.read_csv(folder/'origins.csv')
    expected=pd.read_csv(folder/'cost.csv')
    out=[]
    for (role,arm),g in d.groupby(['split','arm']):
        v=g.pivot(index='file',columns='stride',values='mse')
        assert len(v)==(15 if role=='source_selection' else 12)
        ok=np.isfinite(v[1])&np.isfinite(v[20])
        data=expected.query('split==@role and arm==@arm').set_index('stride')
        assert ok.sum()==int(data.loc[1,'completed'])
        out.append(dict(split=role,arm=arm,files=len(v),stride1_completed=sum(ok),stride20_mse=v[20].mean(),
                        stride1_all_mse=v[1].mean() if ok.all() else np.nan,
                        matched_finite_stride1_mse=v.loc[ok,1].mean(),matched_finite_stride20_mse=v.loc[ok,20].mean(),
                        median_file_ratio_on_finite=(v.loc[ok,1]/v.loc[ok,20]).median(),
                        better_finite_files=(v.loc[ok,1]<v.loc[ok,20]).sum()))
    pd.DataFrame(out).to_csv(folder/'paired_completions.csv',index=False)
    f=pd.read_csv(folder/'leads.csv.gz')
    assert (f.groupby(['split','file','arm','stride']).lead.nunique()==200).all()
    means=f.groupby(['split','arm','stride','lead']).mse.agg(lambda a:a.mean() if np.isfinite(a).all() else np.nan)
    means.to_csv(folder/'lead_means.csv')
    fig,axes=plt.subplots(3,1,figsize=(9,8),sharex=True)
    for ax,role in zip(axes,ROLES[1:]):
        panel=means.loc[role]
        for arm,col in [('native','#333333'),('direct','#5167b6'),('gain','#cb7228'),('shift','#239876')]:
            for stride,style in [(20,'-'),(1,'--')]:
                line=panel.loc[arm,stride]
                ax.plot(line.index,line,style,color=col,label=f'{arm} / {stride}',lw=1.2)
        ax.set_yscale('log')
        ax.set(ylabel='Physical MSE',title=role)
        ax.grid(alpha=.2)
    axes[0].legend(ncol=4,fontsize=8)
    axes[-1].set_xlabel('Physical frame (curve ends if a trajectory becomes nonfinite)')
    fig.tight_layout()
    fig.savefig(folder/'stride_200.png',dpi=140)
if __name__=='__main__':main()
