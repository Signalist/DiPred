"""Source-only paired file and condition metrics for direct/flow/joint point means."""
import argparse
import json
import time
import pandas as pd
import numpy as np
from mean_model import HERE,restore,LocationShape,torch
from budget_lib import restored as oldrestore,WidthVelocity
from fit_state import device,load_split
from law import Law
from common import load
from transport import draw
from evaluate import metrics
from point import Local,ROOT as JOINT
from queries import query

def load_flow(seed):
    if seed==42: return oldrestore('correlated',72,'full',4800)
    net=WidthVelocity(72).cuda().eval().requires_grad_(False)
    root=HERE.parents[1]/'residual_campaign'
    ck=root/f'budget_correlated_72_full_seed{seed}_4800.pt'
    if seed==44: ck=root/'wide_confirmation'/ck.name
    net.load_state_dict(torch.load(ck,map_location='cuda')['weights'])
    return net

def draw_mean(net,z,s,law,seed,k):
    gen=torch.Generator(device=z.device).manual_seed(seed)
    noise=law.sample(s,k//2,gen)
    return draw(net,z,s,torch.cat([noise,-noise]),4).mean(0)

class Score:
    def __init__(self):
        self.rows=[];self.leads=[]
    def add(self,rows,name,seed,step,delta,e,v):
        met,seq=metrics(v+delta,v+e,v)
        met['dot']=(e*delta).mean((1,2,3,4))
        met['power']=delta.square().mean((1,2,3,4))
        q=(query(delta)-query(e)).square()
        for i in range(6): met[f'q{i+1}_point_sq_error']=q[:,i]
        tab=pd.DataFrame(torch.stack(list(met.values()),1).cpu().numpy(),columns=met)
        for r,records,curve in zip(rows,tab.to_dict('records'),seq.cpu().numpy()):
            self.rows.append(dict(**r,model=name,seed=seed,step=step,**records))
            self.leads.extend(dict(**r,model=name,seed=seed,step=step,lead=i+1,mse=val) for i,val in enumerate(curve))
    def save(self,out):
        pd.DataFrame(self.rows).to_csv(HERE/(out+'_windows.csv.gz'),index=False)
        pd.DataFrame(self.leads).to_csv(HERE/(out+'_leads.csv.gz'),index=False)

@torch.inference_mode()
def main(args):
    device();law=Law('separable');data=load('source_selection')
    z,e,v=[data[k].cuda() for k in ('z','e','base')]
    raw=load_split('source_selection');assert data['rows']==raw['rows']
    scalar=torch.cat([law.scale(y) for y in z.split(8)])
    stored={}
    if args.flow:
        flows={seed:load_flow(seed) for seed in (42,43,44)}
        diff=Local('difference').cuda().eval()
        diff.load_state_dict(torch.load(JOINT/'difference.pt',map_location='cuda')['weights'])
    for arm in args.arms:
        for seed in args.seeds:
            for step in args.steps:
                tag='selected' if step=='selected' else int(step)
                if arm=='standard' and seed==42 and tag==2250 and not (HERE/'standard_42_2250.pt').exists():tag='selected'
                if not (HERE/f'{arm}_{seed}_{tag}.pt').exists():continue
                stored[arm,seed,step]=restore(arm,seed,tag)
    score=Score(); populations=[]
    for j in range(0,len(z),2):
        sl=slice(j,j+2)
        x,y,sy,vv,meta=z[sl],e[sl],scalar[sl],v[sl],data['rows'][sl]
        if args.flow:
            for a,val in {'strong':torch.zeros_like(y),'spatial':diff(x),'native':raw['b'][sl].cuda()-vv,
                          'linear':raw['linear'][sl].cuda()-vv,'simple':raw['simple'][sl].cuda()-vv}.items():
                score.add(meta,a,0,'base',val,y,vv)
            for seed,net in flows.items():
                d=draw_mean(net,x,sy,law,71107+j,32)
                score.add(meta,'wide_paired32',seed,'4800',d,y,vv)
                ctx=net.encode(x,sy)
                ept=sy*net.adjustment(torch.zeros_like(sy),x.new_zeros(len(x)),ctx)
                score.add(meta,'wide_zero_endpoint',seed,'4800',ept,y,vv)
                moments=[]
                for rep in range(2):
                    g=torch.Generator(device='cuda').manual_seed(699541+j*10+rep)
                    ave=0
                    for _ in range(8):
                        da=draw(net,x,sy,law.sample(sy,16,g),4)
                        ave+=da.mean(0)/8
                    moments.append(ave)
                pop=((moments[0]-y)*(moments[1]-y)).flatten(1).mean(1)
                for r,a in zip(meta,pop.cpu().tolist()):
                    populations.append(dict(**r,seed=seed,population_mse=a))
        for (arm,seed,step),net in stored.items():
            pred=net.location(x,sy)
            score.add(meta,arm,seed,step,pred,y,vv)
            if arm.startswith('joint') and step in ('selected','2250','4800'):
                positive=draw_mean(net,x,sy,law,71107+j,32)
                score.add(meta,arm+'_full_mean',seed,step,pred+positive,y,vv)
    score.save(args.out)
    if populations: pd.DataFrame(populations).to_csv(HERE/'wide_population.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--flow',action='store_true')
    p.add_argument('--arms',nargs='*',default=[])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--steps',nargs='+',default=['selected','2250','4800'])
    p.add_argument('--out',required=True)
    main(p.parse_args())
