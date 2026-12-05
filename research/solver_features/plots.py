import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from .core import OUT,CFG

def main():
    fig,axs=plt.subplots(2,2,figsize=(10,7.2),constrained_layout=True)
    for kind,color in [("B","#b45e30"),("C","#127887")]:
        for seed in CFG["seeds"]:
            d=pd.read_csv(OUT/f"train-dipred-{kind}-{seed}.csv").dropna(subset=["val"])
            axs[0,0].plot(d.step,d.val*1e6,color=color,alpha=.65,label=kind if seed==42 else None)
    axs[0,0].set(xlabel="Training steps",ylabel="Source validation warm MSE (×10⁻⁶)")
    axs[0,0].legend()
    f=pd.read_csv(OUT/"file-seed.csv.gz").query("phase=='all' and component=='total'")
    z=f.pivot_table(index="re",columns="arm",values="mse")
    for arm in ["base_full","B","C","C_fixed"]:
        axs[0,1].plot(range(len(z)),100*(1-z[arm]/z.full3),"o-",label=arm)
    axs[0,1].axhline(0,color=".4",lw=.6);axs[0,1].set(xticks=range(len(z)),xticklabels=z.index.astype(int),
        xlabel="Held Re",ylabel="Gain vs full online ridge (%)");axs[0,1].tick_params(axis="x",rotation=30)
    axs[0,1].legend(fontsize=8)
    t=pd.read_csv(OUT/"leads.csv").groupby(["role","lead","arm"]).mse.mean().unstack()
    for role,ax in zip(["dev","test"],axs[1]):
        a=t.loc[role]
        for arm in ["B","C","C_fixed","E"]:
            ax.plot(a.index,(a[arm]-a.full3)*1e6,label=arm)
        ax.axhline(0,color=".4",lw=.6);ax.set(xlabel=f"Forecast lead ({role})",ylabel="Excess MSE vs full online ridge (×10⁻⁶)")
        ax.legend(fontsize=8)
    fig.savefig(OUT/"representation.png",dpi=170);plt.close(fig)

if __name__=="__main__":main()
