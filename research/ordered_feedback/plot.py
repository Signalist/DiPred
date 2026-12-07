"""Nine-window comparison at each protocol's native error scale."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .register import RESULT,HERE,read,SEEDS

def main():
    refs=read(RESULT/'reference.json')
    fig,axes=plt.subplots(2,3,figsize=(10,5.5),sharex=True)
    for row,proto in enumerate(('A','B')):
        for col,role in enumerate(('locked12','historical22','cylinder7')):
            ax=axes[row,col]
            for arm,color,style in [('reference','#172d45','-'),('ordered','#b64b28','-'),('direct','#3c826b','--')]:
                paths=[RESULT/role/f'{proto}-{refs[proto]}-blocks.csv.gz'] if arm=='reference' else [
                    RESULT/role/f'{proto}-{arm}-{seed}-blocks.csv.gz' for seed in SEEDS]
                vals=pd.concat([pd.read_csv(p,usecols=['file','block','mse']) for p in paths])
                v=vals.groupby(['file','block']).mse.mean().groupby('block').mean()*1e6
                ax.plot(v.index,v,color=color,ls=style,lw=1.9,label=arm)
            ax.set_title(f'{proto} · {role}',fontsize=10)
            for side in ('top','right'):ax.spines[side].set_visible(False)
            if col==0:ax.set_ylabel('Physical MSE × 10⁶')
            if row==1:ax.set_xlabel('20-frame forecast block')
            ax.set_xticks([1,3,5,7,9])
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=3,frameon=False)
    fig.tight_layout(rect=(0,0,1,.94))
    fig.savefig(RESULT/'window-errors.png',dpi=180)
    plt.close(fig)
if __name__=='__main__':main()
