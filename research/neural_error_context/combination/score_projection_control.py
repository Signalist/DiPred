"""Field-level paired comparison of the smooth equal-rank refuter and the actual projected operator."""
import argparse
import pandas as pd
import torch
from combine_data import ROOT,device
from bank_twelve import AugmentedLibrary
from smooth_refuter import inputs
from combine_score import PHASES,batches,metrics
from extended_score import selection_batches
from spectral_history import SpectralHistory
from projected_issue import Projected,geometry,representations,field

@torch.inference_mode()
def run(roles):
    device();lib=AugmentedLibrary();hist=SpectralHistory();n=Projected('signed').cuda().eval()
    n.load_state_dict(torch.load(ROOT/'smooth_multi_42.pt',map_location='cuda')['weights'])
    nets={}
    for arm in ('signed','raw_q','parallel','power','x_only'):
        p=ROOT.parent/f'project_{arm}_multi_42.pt';l=ROOT.parent/f'project_{arm}_multi_42_curve.csv'
        if p.is_file() and l.is_file() and pd.read_csv(l,usecols=['step']).step.max()==1500:
            net=Projected(arm).cuda().eval();net.load_state_dict(torch.load(p,map_location='cuda')['weights']);nets[arm]=net
    for role in roles:
        raw=[];frame=[]
        for x,b,v,y,rows,_ in (selection_batches() if role=='sim_validation' else batches(role)):
            x,b,v,y=(t.cuda() for t in (x,b,v,y));arr,_,_=lib(x,b,v);q=arr[:,:,10]
            h,e,s,d,qd,par,nv=geometry(hist,x,q)
            f,u,sc,_=inputs(x,arr);out={'smooth_equal_rank':s+field((n(f,sc)[...,None]*u).sum(-2)),'S':s,'BIV':q}
            for arm,net in nets.items():
                z,basis,scale=representations(x,h,e,s,d,qd,par,nv,arm)
                out[arm]=s+field((net(z,scale)[...,None]*basis).sum(-2))
            for key,z in out.items():
                m,names,l=metrics(z,y,b,h)
                for row,r,lf in zip(rows,m,l):
                    raw.append(dict(**row,arm=key,**dict(zip(names,r.tolist()))))
                    frame.append(dict(**row,arm=key,**{f'f{j+1:02d}':t for j,t in enumerate(lf.tolist())}))
        df=pd.DataFrame(raw);prefix=ROOT/f'project_refuter_{role}'
        df.to_csv(f'{prefix}_windows.csv.gz',index=False);pd.DataFrame(frame).to_csv(f'{prefix}_leads.csv.gz',index=False)
        a=df[df.unique].groupby(['split','file','arm'])[list(names)].mean().groupby(['split','arm']).mean().reset_index()
        a.to_csv(f'{prefix}_unique.csv',index=False);print(role,len(df),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+',choices=[*PHASES,'sim_validation']);run(p.parse_args().roles)
