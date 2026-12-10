"""Train matched signed-query correctors. Use whole source Re groups for model selection."""
import argparse,csv,hashlib,json,time,os
from pathlib import Path
from paths import HERE
import numpy as np
import pandas as pd
import torch
from operator_net import build_model
from data_src import prepare
from fit_state import device,probability

@torch.no_grad()
def validation(net,va):
    records=[];ratios=[];dev=next(net.parameters()).device
    for kind,arrays in va['views'].items():
        local=[]
        for i in range(0,len(va['rows']),6):
            x,q,y,h=[a[i:i+6].to(dev) for a in arrays];p,c,d,w,z=net(x,q,h,True)
            ms=lambda v:v.square().flatten(1).mean(1)
            vals=torch.stack([ms(a-y) for a in [p,h,q,c]]+[ms(d),((y-c)*d).flatten(1).mean(1),w.flatten(1).mean(1),z.flatten(1).var(1)],1)
            for r,v in zip(va['rows'][i:i+6],vals.cpu().tolist()):local.append(dict(**r,kind=kind,**dict(zip(['mse','hist','q','blend','energy','dot','trust','state_var'],v))))
        g=pd.DataFrame(local).groupby(['re','file']).mean(numeric_only=True).groupby('re').mean();ratios.append(float((g.mse/g[['hist','q']].min(axis=1)).mean()));records+=local
    return ratios,records

def move(obj,dev):return {k:[a.to(dev) for a in v] for k,v in obj['views'].items()}

def train(arm,seed,steps,tr,va,arrays):
    torch.manual_seed(seed);idx=np.random.default_rng(seed);ids=idx.choice(len(tr['rows']),(steps,6),p=probability(tr['rows']));kinds=idx.choice(list(arrays),steps,p=(.5,.25,.25));net=build_model(arm).cuda().to(memory_format=torch.channels_last)
    op=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001);best=float('inf');tag=f'{arm}_{seed}_{steps}';ck=HERE/(tag+'.pt');start=time.perf_counter();curve=HERE/(tag+'_curve.csv');bestrec=[]
    with curve.open('w') as out:
        wr=csv.DictWriter(out,fieldnames=['update','train_view','loss','physical','early','late','state_var','field_energy','field_dot','grad','encoder_grad','val_nominal','val_slow','val_noise','val_score','seconds']);wr.writeheader()
        for t in range(steps+1):
            row={'update':t}
            if t%150==0 or t==steps:
                results,rec=validation(net,va);score=float(np.array([.5,.25,.25])@np.log(results));row.update(zip(('val_nominal','val_slow','val_noise'),results));row['val_score']=score
                if score<best:
                    best=score;bestrec=rec;tmp=ck.with_suffix('.tmp');torch.save(dict(arm=arm,seed=seed,step=t,steps=steps,score=score,ratios=results,weights=net.state_dict()),tmp);os.replace(tmp,ck)
                print(tag,t,np.round(results,5),score,flush=True)
            if t<steps:
                ii=ids[t];k=kinds[t];x,q,y,h=[a[ii] for a in arrays[k]]
                var=(x-x.mean(2,keepdim=True)).square().mean((1,2,3,4))+4.e-6
                with torch.autocast('cuda',dtype=torch.bfloat16):p,c,d,w,z=net(x,q,h,True)
                err=(p-y).square().mean((1,3,4));loss=(err.mean(1)/var).mean();op.param_groups[0]['lr']=.001 if t<steps*.67 else .0003
                op.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3.);op.step()
                row.update(train_view=k,loss=float(loss),physical=float(err.mean()),early=float(err[:,:5].mean()),late=float(err[:,-5:].mean()),state_var=float(z.var()),field_energy=float(d.square().mean()),field_dot=float(((y-c)*d).mean()),grad=float(gn),encoder_grad=float(net.value[0].weight.grad.norm()))
            row['seconds']=time.perf_counter()-start;wr.writerow(row)
            if t%150==0:out.flush()
    pd.DataFrame(bestrec).to_csv(HERE/(tag+'_source.csv'),index=False)
    with (HERE/'runs.jsonl').open('a') as f:
        f.write(json.dumps(dict(tag=tag,rows=len(tr['rows']),updates=steps,params=sum(a.numel() for a in net.parameters()),trainable=sum(a.numel() for a in net.parameters() if a.requires_grad),seconds=time.perf_counter()-start,sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),score=best,training=tr['identity'],validation=va['identity'],code=hashlib.sha256((HERE/'operator_net.py').read_bytes()).hexdigest()))+'\n')
if __name__=='__main__':
    arg=argparse.ArgumentParser();arg.add_argument('--arms',nargs='+',default=['signed','square','raw','mispair','xonly','gate_only','direct']);arg.add_argument('--steps',type=int,default=900);arg.add_argument('--seeds',nargs='+',type=int,default=[42]);a=arg.parse_args();device();tr=prepare('fit');va=prepare('source_selection');arrays=move(tr,'cuda')
    for seed in a.seeds:
        for arm in a.arms:train(arm,seed,a.steps,tr,va,arrays)
