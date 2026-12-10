import argparse,json,time,os,fcntl
import numpy as np,pandas as pd
from local_paths import ROOT,ROLES,device,torch,probabilities
from hist_field import HistoryField,NAMES,ARM_NAMES
from evidence import bundle,sha

@torch.inference_mode()
def assess(net,data):
    risks={};allrows=[];leads=[]
    for role in ('source_selection','sim_validation'):
        arr,meta,pr=data[role];records=[]
        for i in range(0,len(meta),6):
            sl=slice(i,i+6);args=[arr[k][sl] for k in NAMES];y=arr['y'][sl]
            p,ctr,c,w,state=net(*args,True)
            vals=torch.stack([(v-y).square().mean((1,3,4)) for v in
                (p,ctr,args[1],args[2],args[3],args[4],args[5],args[6],args[7],args[0][:,:,-1:],args[0].mean(2,keepdim=True))],-1)
            for rec,by_lead in zip(meta[sl],vals.cpu().numpy()):
                keys=('mse','center','q','H','E','S','A','AX','transition','last','mean')
                records.append(dict(role=role,**rec,**dict(zip(keys,by_lead.mean(0)))))
                leads.extend(dict(role=role,**rec,lead=t+1,**dict(zip(keys,row))) for t,row in enumerate(by_lead))
        risks[role]=float(pr@np.array([r['mse'] for r in records]));allrows+=records
    return np.mean(list(risks.values())),risks,allrows,leads

def train(arm,seed,steps,data):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);net=HistoryField(arm).cuda().to(memory_format=torch.channels_last);start=time.perf_counter()
    opt=torch.optim.AdamW(net.parameters(),lr=.0007,weight_decay=.0001);tag=f'{arm}_{seed}_{steps}';hist=[];best=float('inf')
    ids={r:rng.choice(len(data[r][1]),(steps,4),p=data[r][2]) for r in ['fit','sim_fit']}
    for step in range(steps+1):
        row={'step':step}
        if step%150==0 or step==steps:
            score,risk,obs,leads=assess(net,data);row.update(risk,risk=score);print(tag,step,{r:round(v*1e6,2) for r,v in risk.items()},flush=True)
            if score<best:
                best=score;fn=ROOT/(tag+'.pt');tp=fn.with_suffix('.tmp')
                torch.save(dict(arm=arm,seed=seed,weights=net.state_dict(),step=step,budget=steps,criterion=score,parts=risk),tp);os.replace(tp,fn)
                pd.DataFrame(obs).to_csv(ROOT/(tag+'_windows.csv'),index=False);pd.DataFrame(leads).to_csv(ROOT/(tag+'_leads.csv.gz'),index=False)
        if step<steps:
            parts={k:torch.cat([data[r][0][k][ids[r][step]] for r in ['fit','sim_fit']]) for k in (*NAMES,'y')}
            with torch.autocast('cuda',dtype=torch.bfloat16):p,anchor,d,w,z=net(*[parts[k] for k in NAMES],True)
            er=(p-parts['y']).square().mean((0,1,3,4));loss=er.mean()/.0004
            opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),3.)
            opt.param_groups[0]['lr']=.0007 if step<steps*2/3 else .0002;opt.step()
            row.update(mse=er.mean().item(),first5=er[:5].mean().item(),last5=er[-5:].mean().item(),energy=d.square().mean().item(),alignment=(d*(parts['y']-anchor)).mean().item(),state_variance=z.var().item(),grad=g.item(),body_grad=net.body[0].weight.grad.norm().item())
        row['seconds']=time.perf_counter()-start;hist.append(row)
        if step%150==0:pd.DataFrame(hist).to_csv(ROOT/(tag+'_curve.csv'),index=False)
    receipt=dict(tag=tag,seed=seed,steps=steps,params=sum(v.numel() for v in net.parameters()),clock=time.perf_counter()-start,model=sha(ROOT/'hist_field.py'),history=sha(ROOT/'history.pt'),weights=sha(ROOT/(tag+'.pt')))
    with (ROOT/'runs.jsonl').open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.seek(0)
        prior=[json.loads(line) for line in f if line.strip()]
        f.seek(0);f.truncate()
        for row in [v for v in prior if v['tag']!=tag]+[receipt]:f.write(json.dumps(row)+'\n')
        f.flush()

def load():
    data={};identities={}
    for role in ROLES:
        d=bundle(role);data[role]=({k:v.cuda() for k,v in d['inputs'].items()},d['rows'],probabilities(d['rows']));identities[role]=d['identity']
    (ROOT/'source_identities.json').write_text(json.dumps(identities,indent=2)+'\n')
    return data
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--arms',nargs='+',default=ARM_NAMES);a.add_argument('--steps',type=int,default=900);a.add_argument('--seeds',nargs='+',type=int,default=[42]);args=a.parse_args()
    device();data=load()
    for seed in args.seeds:
        for arm in args.arms:train(arm,seed,args.steps,data)
