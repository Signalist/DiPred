import json
import sys
import pandas as pd
import torch
from issue_basis import ROOT
from utility_fit import device,preload
from defect_fit import add_defect,fit,D
from defect_net import load_defect_net
from dynamics import restore_evolution
from utility_eval import metrics


def run(seeds):
    device()
    training=preload('fit');valid=preload('source_selection')
    for seed in seeds:
        evo=restore_evolution(seed)
        tr=add_defect(training,evo);va=add_defect(valid,evo)
        for arm in ['kindirect','defdirect']:
            if not (seed==42 and arm=='defdirect'):
                fit(arm,seed,1800,tr,va)
        with torch.inference_mode():
            rows=[];z,w,s,e,meta,*_=va
            for arm in ['kindirect','defdirect']:
                net=load_defect_net(arm,seed)
                de=D(va,arm)
                for j in range(0,len(z),4):
                    ix=slice(j,j+4)
                    y=net(z[ix],w[ix],s[ix],de[ix])[0];m=metrics(e[ix],y,w[ix])
                    arr=torch.stack(list(m.values()),1).tolist()
                    rows.extend(dict(role='source_selection',arm=arm,seed=seed,**r,**dict(zip(m,vals))) for r,vals in zip(meta[ix],arr))
            pd.DataFrame(rows).to_csv(ROOT/f'utility_dense_{seed}_windows.csv.gz',index=False)
        del tr,va
        print('dense complete',seed,flush=True)


if __name__=='__main__':run(list(map(int,sys.argv[1:])) or [42,43,44])
