"""Source-triggered capacity/optimization check, specified before held evaluation."""
from .data import OUT,PRIMARY,Bank,configure,digest,loadjson,write_json
from .train import SEEDS,WEIGHTS,train
from .study import val_score,path

def main():
    configure()
    choices=loadjson(OUT/"screen-selection.json")
    weights={};decisions=[]
    for back in PRIMARY:
        fit=Bank("fit",back);val=Bank("val",back)
        def run(k,s,tag,steps):
            p=train(back,k,s,tag,fit,val,steps=steps)
            weights[p.name]=digest(p)
            return p
        for seed in SEEDS:
            for k in ("conv3","conv3_state","conv3_none"):run(k,seed,"adam",1500)
        for k,tag in [(choices[back],"confirm"),("conv3","adam")]:
            p=run(k,42,"long",3600)
            base=path(back,k,42,tag)
            gain=100*(val_score(base)-val_score(p))/float((val.y[val.warm]-val.b[val.warm]).square().mean())
            decisions.append(dict(back=back,kind=k,more_seeds=bool(gain>=.5),validation_gain_points=gain))
            if gain>=.5:
                for seed in SEEDS[1:]:run(k,seed,"long",3600)
    write_json(OUT/"extension-lock.json",dict(weights=weights,decisions=decisions))
if __name__=="__main__":main()
