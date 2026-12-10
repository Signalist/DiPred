"""Full observed source likelihood and region-score curves from real training receipts."""
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from coupled_model import ROOT


def main():
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for name,color,style in [('haar','#135d75','-'),('pixels','#c84926','-'),
                            ('haarscore','#135d75','--'),('pixelscore','#c84926','--')]:
        df=pd.read_csv(ROOT/f'coupled_{name}_42_training.csv').dropna(subset=['source_Q1'])
        name2={'haar':'Haar, likelihood','pixels':'Pixels, likelihood','haarscore':'Haar, projected CRPS','pixelscore':'Pixels, projected CRPS'}[name]
        axes[0].plot(df.step,df.source_nll,color=color,linestyle=style,marker='.',label=name2)
        axes[1].plot(df.step,df[['source_Q1','source_Q2','source_Q3']].mean(axis=1),color=color,linestyle=style,marker='.')
    for ax,label in zip(axes,['Field negative log likelihood','Regional normalized CRPS (Q1–Q3)']):
        ax.set_xlabel('Optimizer updates')
        ax.set_ylabel(label)
        ax.grid(True,alpha=.18)
    axes[0].legend(frameon=False,fontsize=8)
    fig.savefig(ROOT/'coupled_training_curves.png',dpi=160)


if __name__=='__main__':main()
