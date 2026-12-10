import argparse,fcntl,json,time,os
import numpy as np,pandas as pd,torch
from shadow_data import HERE,get,ROLES,weights,sha,device
from shadow_net import Shadow,ARMS
NAMES=('x','b','ff8','ff12','ff20','y')
@torch.inference_mode()
def assess(net,data):
    parts={};records=[];leads=[]
    for role in ROLES[2:]:
        arr,meta,w=data[role];rr=[]
        for i in range(0,len(meta),5):
            sl=slice(i,i+5);x,b,f,g,h,y=[arr[k][sl] for k in NAMES];p,inner,hist,raw,z,gate,rhs,di=net(x,b,f,g,h,True)
            each=torch.stack([(v-y).square().mean((1,3,4)) for v in (p,h,b,hist,raw)],-1).cpu().numpy()
            for rec,seq in zip(meta[sl],each):
                names=('mse','fforma6','native','adapted_history','initial_history')
                rr.append(dict(**rec,role=role,**dict(zip(names,seq.mean(0)))))
                leads.extend(dict(**rec,role=role,lead=t+1,**dict(zip(names,row))) for t,row in enumerate(seq))
        parts[role]=float(w@np.array([z['mse'] for z in rr]));records+=rr
    return np.mean(list(parts.values())),parts,records,leads

def train(arm,seed,steps,data,folder=HERE,model_class=Shadow):
    rng=np.random.default_rng(seed);torch.manual_seed(seed);net=model_class(arm).cuda();opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    ids={r:rng.choice(len(data[r][1]),(steps,4),p=data[r][2]) for r in ROLES[:2]};tag=f'{arm}_{seed}_{steps}';best=float('inf');history=[];start=time.perf_counter()
    for step in range(steps+1):
        row=dict(step=step)
        if step%150==0 or step==steps:
            score,parts,records,leads=assess(net,data);row.update(parts,criterion=score)
            print(tag,step,{k:round(v*1e6,2) for k,v in parts.items()},flush=True)
            if score<best:
                best=score;fn=folder/(tag+'.pt');tmp=fn.with_suffix('.tmp');torch.save(dict(arm=arm,seed=seed,budget=steps,step=step,weights=net.state_dict(),criterion=score,parts=parts),tmp);os.replace(tmp,fn)
                pd.DataFrame(records).to_csv(folder/(tag+'_windows.csv'),index=False);pd.DataFrame(leads).to_csv(folder/(tag+'_leads.csv.gz'),index=False)
        if step<steps:
            x,b,f,g,h,y=[torch.cat([data[r][0][k][ids[r][step]] for r in ROLES[:2]]) for k in NAMES]
            p,inner,hh,raw,z,gate,rhs,diag=net(x,b,f,g,h,True);err=(p-y).square().mean((0,1,3,4));loss=(.75*err.mean()+.25*inner)/.0004
            opt.zero_grad(set_to_none=True);loss.backward();gn=torch.nn.utils.clip_grad_norm_(net.parameters(),3)
            opt.param_groups[0]['lr']=.001 if step<2*steps/3 else .00025;opt.step()
            row.update(mse=err.mean().item(),first5=err[:5].mean().item(),last5=err[-5:].mean().item(),inner=inner.item(),update_energy=(hh-raw).square().mean().item(),parameter_rms=z.square().mean().sqrt().item(),step_size=net.step.item(),inner_product=((hh-raw)*(y-raw)).mean().item(),gradient=gn.item(),op_gradient=net.op[0].weight.grad.norm().item(),native_weight=gate.tanh().mean().item())
        row['seconds']=time.perf_counter()-start;history.append(row)
        if step%150==0:pd.DataFrame(history).to_csv(folder/(tag+'_curve.csv'),index=False)
    receipt = dict(tag=tag, arm=arm, steps=steps, params=sum(x.numel() for x in net.parameters()),
                   seconds=time.perf_counter()-start, weights=sha(folder/(tag+'.pt')),
                   code=sha(HERE/'shadow_net.py'))
    with (folder/'runs.jsonl').open('a+') as out:
        fcntl.flock(out, fcntl.LOCK_EX)
        out.seek(0)
        previous = [json.loads(line) for line in out if line.strip()]
        out.seek(0)
        out.truncate()
        for row in [entry for entry in previous if entry['tag'] != tag] + [receipt]:
            out.write(json.dumps(row)+'\n')
        out.flush()
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--arms',nargs='+',default=ARMS);ap.add_argument('--steps',type=int,default=900);a=ap.parse_args()
    device();d={}
    for r in ROLES:
        src=get(r);d[r]=({k:v.cuda() for k,v in src['arrays'].items()},src['rows'],weights(src['rows']))
    for seed in a.seeds:
        for mode in a.arms:train(mode,seed,a.steps,d)
