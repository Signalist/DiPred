"""Physical MSE gain of online updates, by lead and by complete held condition."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .source import OUT

def run():
    lead=pd.read_csv(OUT/"leads.csv").query("back=='dipred' and role=='test'")
    z=lead.groupby(["lead","arm"]).mse.mean().unstack()
    re=pd.read_csv(OUT/"by-re.csv").query("back=='dipred'").pivot(index=["role","re"],columns="arm",values="mse")
    fig,axs=plt.subplots(1,2,figsize=(10,3.7),constrained_layout=True)
    for method,label,color in [("amp","Rank-one online","#17678a"),("direct_free","Direct online","#b65126"),
                               ("full3","Full ridge online","#408153")]:
        axs[0].plot(z.index,(z.base_full-z[method])*1e6,label=label,color=color)
        xx=np.arange(len(re))
        offset={"amp":-.24,"direct_free":0,"full3":.24}[method]
        axs[1].bar(xx+offset,100*(1-re[method]/re.base_full),width=.23,color=color)
    axs[0].set(xlabel="Forecast lead",ylabel="MSE reduction vs fixed ridge (×10⁻⁶)",xticks=[1,5,10,15,20])
    axs[0].legend(frameon=False,fontsize=8)
    axs[1].set(xticks=np.arange(len(re)),xticklabels=[f"{int(v)}\n{s}" for s,v in re.index],
               ylabel="MSE reduction vs fixed ridge (%)",xlabel="Held Reynolds number")
    for ax in axs:
        ax.axhline(0,color=".3",lw=.7)
        ax.spines[["right","top"]].set_visible(False)
    fig.savefig(OUT/"held-gain.png",dpi=160)
if __name__=="__main__":run()
