"""Fit solely inside observed prefixes; outside Y is never brought into the training path."""
import hashlib,json,time
import numpy as np,pandas as pd
from local_paths import ROOT,get,device,torch,probabilities
from transition import HistoryTransition

@torch.inference_mode()
def validate(net,pools):
    result=[];risks={}
    for role,(xs,weights,meta) in pools.items():
        records=[]
        for i in range(0,len(xs),8):
            x=xs[i:i+8];values=[]
            for cut in (6,10,14):
                y=x[:,:,cut:];p=net(x[:,:,:cut],y.size(2))
                values.append((p-y).square().flatten(1).mean(1))
            scores=torch.stack(values,1).cpu().tolist()
            for row,s in zip(meta[i:i+8],scores):records.append(dict(role=role,**row,cut6=s[0],cut10=s[1],cut14=s[2],mse=np.mean(s)))
        risks[role]=weights@np.array([r['mse'] for r in records]);result.extend(records)
    return np.mean(list(risks.values())),risks,result

def main(steps=1500):
    device();torch.manual_seed(852);rng=np.random.default_rng(852);pools={}
    for role in ('fit','sim_fit','source_selection','sim_validation'):
        data=get(role);pools[role]=(data['inputs']['x'].cuda(),probabilities(data['rows']),data['rows'])
    starts=time.perf_counter();net=HistoryTransition().cuda().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
    best=float('inf');curve=[]
    for step in range(steps+1):
        row={'update':step}
        if step%150==0 or step==steps:
            val,scores,rec=validate(net,{k:pools[k] for k in ('source_selection','sim_validation')})
            row.update(scores,criterion=val);print('history',step,scores,flush=True)
            if val<best:
                best=val;torch.save(dict(weights=net.state_dict(),update=step,steps=steps,criterion=val,params=sum(p.numel() for p in net.parameters())),ROOT/'history.pt');pd.DataFrame(rec).to_csv(ROOT/'history_inner_windows.csv',index=False)
        if step<steps:
            xs=[]
            for role in ('fit','sim_fit'):
                data,weights,_=pools[role];xs.append(data[rng.choice(len(data),4,p=weights)])
            x=torch.cat(xs);cut=int(rng.integers(4,18));h=int(rng.integers(1,21-cut))
            with torch.autocast('cuda',dtype=torch.bfloat16):p=net(x[:,:,:cut],h)
            losses=(p-x[:,:,cut:cut+h]).square().mean((0,1,3,4));loss=losses.mean()/.0004
            opt.zero_grad(set_to_none=True);loss.backward();g=torch.nn.utils.clip_grad_norm_(net.parameters(),4.)
            opt.param_groups[0]['lr']=.001 if step<steps*2/3 else .00025;opt.step()
            row.update(cut=cut,horizon=h,mse=losses.mean().item(),first=losses[0].item(),last=losses[-1].item(),grad=g.item(),state_grad=net.frame[0].weight.grad.norm().item())
        row['seconds']=time.perf_counter()-starts;curve.append(row)
        if step%150==0:pd.DataFrame(curve).to_csv(ROOT/'history_curve.csv',index=False)
    pd.DataFrame(curve).to_csv(ROOT/'history_curve.csv',index=False)
    print('completed',hashlib.sha256((ROOT/'history.pt').read_bytes()).hexdigest(),flush=True)
if __name__=='__main__':main()
