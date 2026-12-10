import copy
import json
import numpy as np
import pandas as pd
import torch
from fit_state import device,probability
from prepare import CACHE,ROLES
from modes import ROOT as PARENT,Readout,physical
from source_model import ROOT,Source,inputs
from state_data import UNIT,file_hash

def folds(rows):
    by_re=pd.DataFrame(rows)[['file','re']].drop_duplicates().groupby('re').file.apply(list)
    # Round robin across sorted Reynolds numbers so no operating group is split.
    return {name:i%3 for i,(_,files) in enumerate(by_re.items()) for name in files}

def data(role):
    packed=torch.load(CACHE/(role+'.pt'))
    return packed['rows'],inputs(packed['pixel_features']).cuda(),(packed['truth']-packed['direct']).cuda()

def run(arm,seed,fold,tr,val,assignment):
    rows,x,y=tr
    ix=np.array([j for j,row in enumerate(rows) if assignment[row['file']]!=fold])
    probs=probability([rows[j] for j in ix])
    vw=torch.tensor(probability(val[0]),dtype=torch.float32,device='cuda')
    # Separate RMS per feature stream, trained only on this fold's fitting windows.
    sumsq=x.new_zeros(4)
    for block in np.array_split(ix,max(1,len(ix)//12)):
        v=x[block].reshape(-1,2,4,20,32,64)
        sumsq+=v.square().mean((0,1,3,4,5))*len(block)
    scale=(sumsq/len(ix)).sqrt().clamp_min(.01).repeat_interleave(20).reshape(1,1,80,1,1)
    torch.manual_seed(seed)
    net=Source(arm).cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    order=np.random.default_rng(seed).choice(ix,size=(900,12),p=probs)
    best=float('inf')
    logs=[]
    for step in range(901):
        vmse=float('nan')
        if step%75==0:
            with torch.no_grad():
                vals=[]
                for j in range(0,len(vw),10):
                    ids=slice(j,j+10)
                    err=net(val[1][ids]/scale)-val[2][ids]
                    vals.append(err.square().mean((1,2,3,4)))
                vmse=(torch.cat(vals)@vw).item()
                if vmse<best:
                    best=vmse
                    ck=dict(model=copy.deepcopy(net.state_dict()),scale=scale.cpu(),step=step,
                            arm=arm,fold=fold,seed=seed,training_files=sorted({rows[j]['file'] for j in ix}))
        if step==900:
            logs.append(dict(step=step,val=vmse))
            break
        ids=order[step]
        opt.zero_grad(set_to_none=True)
        loss=((net(x[ids]/scale)-y[ids])/UNIT).square().mean()
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
        opt.step()
        logs.append(dict(step=step,val=vmse,train_mse=loss.item()*UNIT**2,grad=float(grad)))
    tag=f'{arm}_{fold}_{seed}'
    torch.save(ck,ROOT/(tag+'.pt'))
    pd.DataFrame(logs).to_csv(ROOT/(tag+'.csv.gz'),index=False)
    print(tag,'files',len(ck['training_files']),'step',ck['step'],'MSE',best,flush=True)

if __name__=='__main__':
    device()
    receipt=json.loads((PARENT/'verification.json').read_text())
    for role in ROLES:
        assert file_hash(CACHE/(role+'.pt'))==receipt['intermediate_cache'][role],role
    train,valid=data('fit'),data('source_selection')
    assignment=folds(train[0])
    (ROOT/'folds.json').write_text(json.dumps(assignment,sort_keys=True,indent=2)+'\n')
    for fold in (-1,0,1,2):
        for seed in ((42,7,109) if fold==-1 else (42,)):
            for arm in ('point','local'):
                run(arm,seed,fold,train,valid,assignment)
