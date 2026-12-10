"""Precompute sufficient statistics for physical MSE on calibration and held source files."""
import argparse
import json
import time
import numpy as np
import pandas as pd
import torch
from plaus_data import HERE,SOURCE,TRAIN,VAL,device,data,batch,sha
from plaus_net import matched_power,direction
from fit_direction import restore,rank_values
from action import ARMS,arrangement,Calibrate,tile,lift

def rawmodels():
    return {k:restore(k) for k in ('mixed','raw','direct','local')}


def packed(data,models):
    groups={}
    classification=[];oracle=[];sensitivity=[];ident=set()
    for name in ('calibration','validation'):
        groups[name]={}
        for r,d in data[name].items():
            buffers={a:{} for a in ARMS}
            for i in range(0,len(d['rows']),5):
                sl=slice(i,i+5);x,b,c,y,sc,wrong=batch(d,sl);e=y-c
                o=arrangement(x,b,c,models,ARMS)
                if name=='validation':
                    pwr=matched_power(y,c);roll=y.roll(7,2)
                    for k in ('raw','mixed','local'):
                        qs=rank_values(models[k],x,b,[y,c,b[:,:,5],pwr,wrong,roll])
                        for row,signals in zip(d['rows'][sl],qs.T.detach().cpu().numpy()):
                            classification.append(dict(role=r,**row,critic=k,**dict(zip(('true_score','center','issued_band','exact_power','matched_time','rolled_time'),signals))))
                    if not ident:
                        ident.add(True);spec=lambda z:torch.fft.rfft(z,dim=2).abs()
                        rel=((spec(y)-spec(pwr)).norm()/spec(y).norm()).item()
                        err=((spec(y)-spec(roll)).norm()/spec(y).norm()).item()
                        assert max(rel,err)<5e-6
                        p=c[:1];gg,ss=direction(models['mixed'],x[:1],b[:1],p)
                        # Use the positive gradient as unit-RMS probe to avoid a near-zero random projection.
                        probe=gg/gg.square().mean().sqrt().clamp_min(1e-18)
                        eps=3e-6
                        plus=models['mixed'](x[:1],b[:1],p+eps*probe)
                        minus=models['mixed'](x[:1],b[:1],p-eps*probe)
                        exact=(gg*probe).sum().item();finite=((plus-minus)/(2*eps)).item()
                        fd=abs(finite-exact)/max(abs(exact),1e-12)
                        assert fd<.07,(fd,exact,finite)
                        (HERE/'numeric.json').write_text(json.dumps(dict(power_match_relative=rel,roll_relative=err,
                          physical_gradient_dot=exact,finite_difference=finite,relative_direction_error=fd,role=r,window=d['rows'][i]),indent=2)+'\n')
                for a,(f,u) in o.items():
                    dot=tile(u*e);en=tile(u.square());target=tile(e.square())
                    values={'f':f,'dot':dot,'en':en,'target':target,'scale':sc}
                    for q,v in values.items():buffers[a].setdefault(q,[]).append(v)
                    if name=='validation':
                        flat=lambda z:z.flatten(1).mean(1)
                        glob=flat(dot);power=flat(en).clamp_min(1e-20);base=flat(target).clamp_min(1e-20)
                        signed=glob/(base*power).sqrt()
                        ceiling=base-(dot.square()/en.clamp_min(1e-20)).flatten(1).mean(1)
                        pos=base-(dot.clamp_min(0).square()/en.clamp_min(1e-20)).flatten(1).mean(1)
                        vec=torch.stack((base,signed,base-glob.square()/power,ceiling,pos),1).tolist()
                        for row,v in zip(d['rows'][sl],vec):
                            oracle.append(dict(**row,role=r,arm=a,**dict(zip(('mse','cosine','global_oracle','tile_oracle','positive_tile_oracle'),v))))
            groups[name][r]={a:{q:torch.cat(v) for q,v in values.items()} for a,values in buffers.items()}
    pd.DataFrame(classification).to_csv(HERE/'classification.csv.gz',index=False)
    pd.DataFrame(oracle).to_csv(HERE/'oracle.csv.gz',index=False)
    return groups


def fit(g,data,arm,steps,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed)
    model=Calibrate().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.003)
    indices={r:rng.choice(len(d['rows']),(steps,2),p=d['prob']) for r,d in data['calibration'].items()}
    logs=[];start=time.perf_counter()
    for step in range(steps):
        f,dot,en,target,den=[torch.cat([g['calibration'][r][arm][k][indices[r][step]] for r in TRAIN]) for k in ('f','dot','en','target','scale')]
        a=model(f)
        err=target-2*a*dot+a.square()*en
        loss=(err.flatten(1).mean(1)/den).mean();opt.zero_grad(set_to_none=True);loss.backward()
        gn=torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.param_groups[0]['lr']=.003 if step<2*steps/3 else .001
        opt.step();logs.append(dict(step=step+1,objective=loss.item(),mse=err.mean().item(),grad=float(gn),
               alpha_rms=a.square().mean().sqrt().item(),seconds=time.perf_counter()-start))
    tag=f'cal_{arm}_{seed}_{steps}';torch.save(dict(weights=model.state_dict(),arm=arm,steps=steps,seed=seed),HERE/(tag+'.pt'))
    pd.DataFrame(logs).to_csv(HERE/(tag+'_train.csv'),index=False)
    (HERE/(tag+'_receipt.json')).write_text(json.dumps(dict(arm=arm,steps=steps,seed=seed,
       sha=sha(HERE/(tag+'.pt')),params=sum(q.numel() for q in model.parameters()),samples=6*steps,
       source_split_sha=sha(HERE/'source_split.json'),seconds=time.perf_counter()-start),indent=2)+'\n')
    return model.eval().requires_grad_(False)


def load_cal(arm):
    tag='cal_'+arm+'_42_300';p=HERE/(tag+'.pt');assert sha(p)==json.loads((HERE/(tag+'_receipt.json')).read_text())['sha']
    ck=torch.load(p,map_location='cpu');m=Calibrate().cuda().eval().requires_grad_(False);m.load_state_dict(ck['weights']);return m


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--fit',nargs='+',choices=ARMS,default=ARMS)
    cfg=parser.parse_args();device();ds=data();models=rawmodels()
    with torch.no_grad():gs=packed(ds,models)
    for arm in cfg.fit:fit(gs,ds,arm,300,42)
