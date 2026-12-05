"""Full-information outer stream: immutable independent candidate fields, issue all mixtures before reveal."""
import json
import time
import h5py
import numpy as np
import pandas as pd
import torch
from research.reset_innovation.common import WORK,OUT as RESET,RAW
from research.causal_amplitude.source import CACHE as ACACHE,OUT as AMP
from research.solver_features.evaluate import entry
from research.update_mechanism.evaluate import metrics
from .common import OUT,CACHE,context,issue_moments,reveal_moments,rows,layout,field,fingerprint,configure,receipt,loss
from .controller import Control

def panel(role,classic=False):
    lock=json.loads((OUT/"lock.json").read_text())
    tag=role+"-classic" if classic else role
    if classic:
        path=pd.read_csv(OUT/"selection.csv").query("arm=='boa' and discount==1")
        lock.update(models={},discount=1.,eta=float(path.loc[path.mse.idxmin(),"eta"]))
    out=OUT/"raw"/tag;out.mkdir(exist_ok=True,parents=True)
    dest=CACHE/"issued"/tag;dest.mkdir(exist_ok=True,parents=True)
    tickets=[pd.read_csv(p/f"issues-{role}-dipred.csv.gz").set_index(["file","window"]) for p in (RESET,AMP)]
    logs=[];policy=[];moments=[]
    for row in rows(role):
        file=row["file"];start,n=layout(role,row)
        ars=[np.load(p/"issued"/role/"dipred"/(file+".npy"),mmap_mode="r") for p in (WORK,ACACHE)]
        ctl=Control(lock);leads=[];parts=[]
        with h5py.File(RAW/file) as src:
            h=field(src,start)[None].cuda()
            for j in range(n):
                t,u=[v.loc[(file,j+1)] for v in tickets]
                ref=entry(ars[0],j,t,"published",["raw","base_full"])
                cand=entry(ars[1],j,u,"new_issue",["full3","direct_free"])
                assert fingerprint(h)==t.history==u.history and fingerprint(ref["raw"])==t.raw==u.raw
                p=torch.cat([ref["base_full"],cand["full3"],cand["direct_free"]])
                torch.cuda.synchronize();tick=time.perf_counter()
                delta,q=issue_moments(p);ctx=context(h)
                w=ctl.issue(ctx,q)
                if classic:w=dict(P0=w["P0"],P1=w["P1"],P2=w["P2"],boa_classic=w["boa"])
                names=["raw"]+list(w);weights=np.stack(list(w.values()))
                mixed=(p[:1].double()+(delta.flatten(1).T@delta.new_tensor(weights.T)).T.reshape(-1,2,20,32,64)).float()
                pred=torch.cat([ref["raw"],mixed]);torch.cuda.synchronize()
                ms=(time.perf_counter()-tick)*1000
                if j==0:
                    ar=np.lib.format.open_memmap(dest/(file+".npy"),mode="w+",dtype="float32",
                        shape=(n,len(names),2,20,32,64))
                    assert torch.equal(pred,p[:1].expand_as(pred))
                assert torch.equal(mixed[:3],p)
                ar[j]=pred.cpu().numpy();ar.flush();sha=receipt(ar[j])
                y=field(src,start+20*(j+1))[None].cuda()
                a,base=reveal_moments(p,delta,y)
                # All realized losses read from the archived issues, not reconstructed candidate heads.
                archived=torch.from_numpy(ar[j].copy()).cuda()
                l,comp=metrics(archived,y,p[:1],p[1:2])
                leads.append(l);parts.append(comp)
                truth_sha=fingerprint(y)
                logs.append(dict(file=file,window=j+1,raw=t.raw,history=t.history,source0=t.published,
                    source12=u.new_issue,published=sha,reveal=truth_sha,models=" ".join(names),controller_ms=ms))
                moments.append(dict(file=file,window=j+1,re=row["re"],base=base,a1=a[0],a2=a[1],
                    q11=q[0,0],q12=q[0,1],q22=q[1,1],err12=base-(a[0]+a[1])/2+q[0,1]))
                for k,ww in w.items():
                    value=l[names.index(k)].mean()
                    assert abs(value-loss(base,a,q,ww))<1e-9
                    rec=dict(file=file,re=row["re"],window=j+1,arm=k,w0=1-ww.sum(),w1=ww[0],w2=ww[1],mse=value)
                    if k in ctl.pred:
                        for i in range(2):rec[f"pred_gain{i+1}"]=ctl.pred[k][i]*lock["unit"]
                    policy.append(rec)
                ctl.reveal(a);h=y
        for v,levels,measure,cols in [(leads,range(1,21),"lead",["mse"]),
                (parts,["total","mean","dynamic","increment"],"component",["mse","A","Q","A_online","Q_online"])]:
            idx=pd.MultiIndex.from_product([range(1,n+1),names,["u","v"],levels],names=["window","arm","channel",measure])
            pd.DataFrame(np.array(v).reshape(-1,len(cols)),columns=cols,index=idx).to_csv(
                out/(file+"-"+measure+".csv.gz"),float_format="%.10g",compression={"method":"gzip","compresslevel":2})
        print("sealed",role,file,sha[:12],flush=True)
    for kind,r in [("receipts",logs),("weights-loss",policy),("moments",moments)]:
        pd.DataFrame(r).to_csv(OUT/f"{kind}-{tag}.csv.gz",index=False)

if __name__=="__main__":
    import sys
    configure()
    with torch.inference_mode():panel(sys.argv[1],"--classic" in sys.argv)
