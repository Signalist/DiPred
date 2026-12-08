"""Static figures in physical units; all trajectory groups contribute."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .fit import OUT

def diagnosis():
    d=pd.read_csv(OUT/'gradients.csv.gz')
    s=pd.read_csv(OUT/'finite-steps.csv.gz')
    o=pd.read_csv(OUT/'headroom.csv')
    fig,axes=plt.subplots(1,3,figsize=(12.6,3.6),constrained_layout=True)
    ax=axes[0]
    for t,g in d[d.component=='all'].groupby('time'):
        ax.hist(g.cos,bins=np.linspace(-.34,.34,36),histtype='step',label=f't = {t:g}')
    ax.axvline(0,color='0.6',lw=.7)
    ax.set(xlabel='History–future gradient cosine',ylabel='Latent draws',title='Frozen TS')
    ax.legend(fontsize=8)
    ax=axes[1]
    for eta,g in s[s.time==.125].groupby('eta'):
        scale=g.first_order.abs().max()
        ax.scatter(g.first_order/scale,g.delta_f/scale,s=7,alpha=.45,label=f'{eta:g}')
    ax.plot([-1,1],[-1,1],color='0.4',lw=.8)
    ax.set(xlabel='First-order change / scale',ylabel='Measured change / scale',title='Future loss at t = 0.125')
    ax.legend(title='Latent RMS step',fontsize=7,title_fontsize=8)
    ax=axes[2]
    view=o[o.role.isin(['fit','locked12','historical22','cylinder7'])].copy()
    order=['fit','locked12','historical22','cylinder7']
    for offset,proto,color in [(-.18,'A','#367b83'),(.18,'B','#b46939')]:
        sub=view[view.protocol==proto].set_index('role').loc[order]
        x=np.arange(4)+offset
        ax.bar(x,sub.oracle_pct,width=.32,color=color,alpha=.27)
        ax.scatter(x,sub.causal_pct,s=30,marker='o',color=color,label=f'{proto} issued')
    ax.axhline(0,color='0.4',lw=.7)
    ax.set(xticks=np.arange(4),xticklabels=['Fit','Wing 12','Wing 22','Cyl. 7'],
           ylabel='Dynamic MSE reduction (%)',title='Hindsight span vs issued coordinates')
    ax.legend(fontsize=8)
    fig.savefig(OUT/'mechanism.png',dpi=170)
    plt.close(fig)

def long():
    curves=pd.read_csv(OUT/'lead-curves.csv.gz')
    curves['method']=curves.arm.str.split('/').str[0]
    sets=[('reference','#444444'),('coupled','#187a80'),('direct','#ae583f'),('spectral','#65519c')]
    fig,axes=plt.subplots(2,2,figsize=(10,6.5),constrained_layout=True,sharex=True)
    for ax,(role,proto) in zip(axes.flat,[('locked12','A'),('locked12','B'),('historical22','A'),('historical22','B')]):
        sub=curves[(curves.role==role)&(curves.protocol==proto)]
        for name,color in sets:
            g=sub[sub.method==name].groupby('frame').mse.agg(lambda v: np.asarray(v).mean())
            finite=np.isfinite(g)
            ax.plot(g.index,np.where(finite,1e6*g,np.nan),color=color,lw=1.2,label=name)
            if (~finite).any() and finite.any():
                last=g.index[finite][-1]
                ax.plot(last,1e6*g.loc[last],marker='x',color=color)
        for x in range(20,180,20):ax.axvline(x+.5,color='0.85',lw=.6,zorder=-1)
        ax.set(title=f'{role} · protocol {proto}',ylabel='Velocity MSE × 10⁶',xlabel='Published lead (frame)')
        if proto=='A':
            ax.set_yscale('log')
    axes[0,0].legend(ncol=2,fontsize=8)
    fig.savefig(OUT/'rollouts.png',dpi=170)
    plt.close(fig)

if __name__=='__main__':
    diagnosis()
    if (OUT/'lead-curves.csv.gz').exists():long()
