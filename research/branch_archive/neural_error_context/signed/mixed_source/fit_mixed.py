"""Matched original-only and original+simulation training. Sampling and scoring are domain/file balanced."""
import argparse,hashlib,json,time,os,csv
import pandas as pd,numpy as np
from io_mixed import HERE,get,device,torch
from field import MixedField

def probabilities(meta):
    df=pd.DataFrame(meta);n=df.groupby(['domain','file']).origin.transform('size');f=df.groupby('domain').file.transform('nunique');p=1/(n*f*df.domain.nunique());assert abs(p.sum()-1)<1e-7;return p.to_numpy()

def todev(data):return {k:v.cuda() for k,v in data['inputs'].items()}

def bundle(arr,idx):return [arr[k][idx] for k in ['x','q','h','e','s','y']]

@torch.no_grad()
def assess(net,cache,roles):
    records=[];scores={}
    for r in roles:
        vals=[];arr,meta=cache[r]
        for i in range(0,len(meta),6):
            x,q,h,e,s,y=bundle(arr,slice(i,i+6));p,c,d,g,z=net(x,q,h,e,s,True);av=lambda a:a.flatten(1).mean(1)
            per=torch.stack([av((a-y).square()) for a in (p,q,h,e,s,c)]+[av(d.square()),av(d*(y-c)),av(g[:,:,:,0])],1).cpu().tolist()
            cols=['mse','q','h','empirical','spectral','center','field_energy','field_dot','q_weight']
            vals.extend(dict(**a,role=r,**dict(zip(cols,v))) for a,v in zip(meta[i:i+6],per))
        df=pd.DataFrame(vals);scores[r]=float(probabilities(meta)@df.mse.to_numpy());records+=vals
    return float(np.mean(list(scores.values()))),scores,records

def train(arm,seed,mixture,steps,loaded,model_class=MixedField,model_source="field.py",output_dir=HERE):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);tr=['fit']+(['sim_fit'] if mixture=='mixed' else []);va=['source_selection']+(['sim_validation'] if mixture=='mixed' else []);bs=8//len(tr)
    ids={r:rng.choice(len(loaded[r][1]),(steps,bs),p=probabilities(loaded[r][1])) for r in tr};net=model_class(arm).cuda().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.0008,weight_decay=.0001);start=time.perf_counter();tag=f'{mixture}_{arm}_{seed}_{steps}';dest=output_dir/(tag+'.pt');best=float('inf');crew=[]
    with (output_dir/(tag+'_curve.csv')).open('w') as f:
        cols=['update','mse','early','late','value_grad','grad','energy','dot','q_weight','state_var','source_selection','sim_validation','criterion','seconds'];log=csv.DictWriter(f,fieldnames=cols);log.writeheader()
        for k in range(steps+1):
            row=dict(update=k)
            if k%150==0 or k==steps:
                score,parts,rec=assess(net,loaded,va);row.update(parts,criterion=score)
                if score<best:
                    best=score;crew=rec;tmp=dest.with_suffix('.tmp');torch.save(dict(arm=arm,seed=seed,mixture=mixture,steps=steps,update=k,criterion=score,scores=parts,weights=net.state_dict()),tmp);os.replace(tmp,dest)
                print(tag,k,{r:round(v*1e6,2) for r,v in parts.items()},flush=True)
            if k<steps:
                lists=[bundle(loaded[r][0],ids[r][k]) for r in tr];x,q,h,e,s,y=[torch.cat(col) for col in zip(*lists)]
                with torch.autocast('cuda',dtype=torch.bfloat16):p,c,d,g,z=net(x,q,h,e,s,True)
                er=(p-y).square().mean((0,1,3,4));loss=er.mean()/(.02**2);opt.zero_grad(set_to_none=True);loss.backward();grad=torch.nn.utils.clip_grad_norm_(net.parameters(),3);opt.param_groups[0]['lr']=.0008 if k<steps*2/3 else .0002;opt.step();row.update(mse=float(er.mean()),early=float(er[:5].mean()),late=float(er[-5:].mean()),value_grad=float(net.value[0].weight.grad.norm()),grad=float(grad),energy=float(d.square().mean()),dot=float((d*(y-c)).mean()),q_weight=float(g[:,:,:,0].mean()),state_var=float(z.var()))
            row['seconds']=time.perf_counter()-start;log.writerow(row)
            if k%150==0:f.flush()
    pd.DataFrame(crew).to_csv(output_dir/(tag+'_source.csv'),index=False)
    with (output_dir/'runs.jsonl').open('a') as fh:fh.write(json.dumps(dict(tag=tag,train_roles=tr,validation_roles=va,samples_per_update={r:bs for r in tr},weights=hashlib.sha256(dest.read_bytes()).hexdigest(),seconds=time.perf_counter()-start,params=sum(a.numel() for a in net.parameters()),budget=steps,code=hashlib.sha256((HERE/model_source).read_bytes()).hexdigest()))+'\n')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('mixture',choices=['original','mixed']);a.add_argument('--arms',nargs='+',default=['signed','raw','generic','xonly','blend','mispair','square']);a.add_argument('--seeds',nargs='+',type=int,default=[42]);a.add_argument('--steps',type=int,default=1500);args=a.parse_args();device();rr=['fit','source_selection']+(['sim_fit','sim_validation'] if args.mixture=='mixed' else []);data={r:get(r) for r in rr};(HERE/(args.mixture+'_identities.json')).write_text(json.dumps({r:d['identity'] for r,d in data.items()},indent=2)+'\n');loaded={r:(todev(d),d['rows']) for r,d in data.items()}
    for seed in args.seeds:
        for arm in args.arms:train(arm,seed,args.mixture,args.steps,loaded)
