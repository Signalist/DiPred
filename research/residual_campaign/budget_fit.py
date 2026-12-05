"""Reproduce the two historical optimizer phases and extend the published weights."""
import csv
import json
import time
import hashlib

import numpy as np
from budget_lib import HERE, ROOT, OLD, WidthVelocity, restored, weights, torch
from fit_transport import prepare, validation_rows, batch_loss
from fit_state import device, probability
from law import Law

def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(arm,width,view,begin,stop,fit,valid,prior,seed=42):
    z,s,e,rows=fit
    vw=torch.tensor(probability(valid[3]),device='cuda',dtype=torch.float32)
    torch.manual_seed(seed)
    net=(WidthVelocity(width,view).cuda() if not begin else restored(arm,width,view,begin).requires_grad_(True)).train()
    vg=torch.Generator(device='cuda').manual_seed(8241)
    vs=valid[1]
    pairs=[(prior.sample(vs,1,vg)[0]/vs,(torch.rand(len(vs),device='cuda',generator=vg)+i)/4) for i in range(4)]
    clock=time.perf_counter()
    fields=['step','train_loss','val_loss','gradient','condition_gradient','seconds','lr']
    filename=f'budget_{arm}_{width}_{view}' + (f'_seed{seed}' if seed!=42 else '')
    output_weight=lambda step: weights(arm,width,view,step) if seed==42 else HERE/f'{filename}_{step}.pt'
    with (HERE/(filename+'.csv')).open('w',newline='') as out:
        log=csv.DictWriter(out,fieldnames=fields)
        log.writeheader()
        for step in range(begin,stop+1):
            if step in (0,2400,4800):
                phase=step//2400
                order=np.random.default_rng([42,424800,427200][phase]+seed-42).choice(len(z),(2400,8),p=probability(rows))
                rng=torch.Generator(device='cuda').manual_seed([15942,42800,42703][phase]+seed-42)
                opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.0001)
            lr=.001 if step<1600 else .00025
            row=dict(step=step,lr=lr)
            if step%150==0:
                row['val_loss']=(validation_rows(net,valid,pairs)@vw).mean().item()
            if step%1200==0 and step>begin:
                torch.save(dict(weights=net.state_dict(),step=step,arm=arm,width=width,view=view),
                           output_weight(step))
            if step<stop:
                for group in opt.param_groups:
                    group['lr']=lr
                ix=order[step%2400]
                a=prior.sample(s[ix],1,rng)[0]/s[ix]
                t=torch.rand(len(ix),device='cuda',generator=rng)
                loss=batch_loss(net,z[ix],s[ix],e[ix],a,t).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad=torch.nn.utils.clip_grad_norm_(net.parameters(),2)
                row.update(train_loss=loss.item(),gradient=grad.item(),
                           condition_gradient=net.condition[0].weight.grad.norm().item())
                opt.step()
            row['seconds']=time.perf_counter()-clock
            log.writerow(row)
            if step%150==0:
                out.flush()
    ck=output_weight(stop)
    receipt=dict(run_id=filename,status='completed',arm=arm,width=width,condition=view,start=begin,
                 stop=stop,steps=stop-begin,batch=8,seed=seed,parameters=sum(p.numel() for p in net.parameters()),
                 seconds=time.perf_counter()-clock,loss=row['val_loss'],weight_sha256=checksum(ck),
                 source_checkpoint=checksum(weights(arm,width,view,begin)) if begin else None,
                 fit_and_source_manifest_hash=checksum(OLD/'reference_error_states'/'inputs.json'))
    with (HERE/'budget_runs.jsonl').open('a') as outf:
        outf.write(json.dumps(receipt)+'\n')
    print(receipt,flush=True)

if __name__=='__main__':
    device()
    priors={arm:Law(law) for arm,law in [('correlated','separable'),('white','independent')]}
    fit,valid=prepare('fit',priors['correlated']),prepare('source_selection',priors['correlated'])
    import argparse
    ap=argparse.ArgumentParser()
    ap.add_argument('--repeat-width',type=int)
    args=ap.parse_args()
    if args.repeat_width:
        run('correlated',args.repeat_width,'full',0,4800,fit,valid,priors['correlated'],seed=43)
        raise SystemExit
    for arm,width,view,begin,stop in [('correlated',32,'full',0,4800),('correlated',72,'full',0,4800),
           ('correlated',48,'scale',0,4800),('correlated',48,'null',2400,4800),
           ('correlated',48,'full',4800,7200),('white',48,'full',4800,7200)]:
        run(arm,width,view,begin,stop,fit,valid,priors[arm])
