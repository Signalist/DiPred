"""Lock the scalar feedback-strength control and score context retrieval using source validation."""
import time
import sys
import json
import pandas as pd
import torch
from .core import CFG,OUT,data,get_model,Encoder,columns,configure,digest,write_json
from .stream import FixedStream,NeuralStream

def models(back):
    lock=json.loads((OUT/f"lock-{back}.json").read_text());nets={}
    for name,sha in lock.items():assert digest(OUT/name)==sha
    for kind in ("B","C"):
        for seed in CFG["seeds"]:
            c=torch.load(OUT/f"{back}-{kind}-{seed}.pt",map_location="cuda")
            net=Encoder().cuda().eval().requires_grad_(False);net.load_state_dict(c["state"])
            nets[kind,seed]=(net,c["unit"])
    return nets

def run(back):
    nets=models(back);m=get_model(back)
    sd=torch.load(OUT/f"scale-{back}.pt",map_location="cuda")["sd"]
    records=[];counter={}
    for file,xs,ys in data(back,"val"):
        nst={key:NeuralStream(net,unit,key[0]) for key,(net,unit) in nets.items()}
        fs=FixedStream(m,sd)
        p=xs.new_zeros(1,2,20,32,64)
        for j,(x,e) in enumerate(zip(xs,ys)):
            fix=fs.issue(x.double(),p)
            for k,v in fix.items():
                records.append(dict(file=file,window=j+2,arm=k,seed=-1,mse=float((columns(v)[0]-e).square().mean())))
            fs.reveal(e.double())
            for (kind,seed),st in nst.items():
                pred=st.issue(x,p)
                for k,v in pred.items():
                    records.append(dict(file=file,window=j+2,arm=k,seed=seed,mse=float((columns(v)[0]-e).square().mean())))
                delta=columns(pred[kind]-pred[kind+"_fixed"])[0].double()
                err=e-columns(pred[kind+"_fixed"])[0]
                key=f"{kind}-{seed}"
                a,q=counter.get(key,(0.,0.));counter[key]=(a+float((err*delta).mean()),q+float(delta.square().mean()))
                st.reveal(e.double())
    d=pd.DataFrame(records);d.to_csv(OUT/f"validation-{back}.csv.gz",index=False)
    strength={k:a/q for k,(a,q) in counter.items()}
    write_json(OUT/f"strength-{back}.json",strength)
    print((d.groupby("arm").mse.mean()*1e6).round(4).to_string())
    print("validation scales",strength)

if __name__=="__main__":
    configure()
    with torch.inference_mode():run(sys.argv[1])
