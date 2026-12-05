"""Target-visible source diagnostics only. No access from the deployment-weight API."""
import numpy as np
import pandas as pd
from .common import OUT,best,unpack,loss,write_json

def main():
    output=[];summary=[]
    for role in ("fit","val"):
        d=pd.read_csv(OUT/f"source-{role}.csv.gz")
        _,ga,gq=unpack(d.groupby("file").mean(numeric_only=True).mean().to_frame().T)
        fixed=best(ga[0],gq[0])
        scale=float(np.clip(ga[0,0]/(2*gq[0,0,0]),0,1))
        for file,g in d.groupby("file"):
            base,a,q=unpack(g)
            local=best(a.mean(0),q.mean(0))
            window=np.stack([best(aa,qq) for aa,qq in zip(a,q)])
            for nm,w in [("P0",[0.,0.]),("P1",[1.,0.]),("P2",[0.,1.]),("fixed",fixed),
                         ("scale",[scale,0.]),("trajectory_oracle",local),("window_oracle",window)]:
                w=np.broadcast_to(w,(len(g),2));l=loss(base,a,q,w)
                for j,(v,ww) in enumerate(zip(l,w)):
                    output.append(dict(role=role,file=file,window=j+1,arm=nm,mse=v,w1=ww[0],w2=ww[1]))
        tab=pd.DataFrame(output).query("role==@role").groupby(["arm","file"]).mse.mean().groupby("arm").mean()
        summary.extend(dict(role=role,arm=k,mse=v,gain_vs_P1=100*(1-v/tab.P1)) for k,v in tab.items())
        print(role,"MSE x1e6",tab.mul(1e6).round(3).to_dict(),"fixed",fixed,flush=True)
    oracle_gain=100*(1-tab.window_oracle/tab.P1)
    write_json(OUT/"gate.json",dict(source="val",window_oracle_gain=oracle_gain,advance=bool(oracle_gain>=1),
        fixed=fixed.tolist(),scale=scale,best_single=tab.loc[["P0","P1","P2"]].idxmin()))
    pd.DataFrame(output).to_csv(OUT/"source-oracle-windows.csv.gz",index=False)
    pd.DataFrame(summary).to_csv(OUT/"source-oracle.csv",index=False)

if __name__=="__main__":main()
