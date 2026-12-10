"""Fixed pointwise-hull counterexample on A's full-field gain. Oracle targets are scored only."""
import argparse,sys
import pandas as pd
import torch
from combine_data import ROOT,device
from bank_twelve import AugmentedLibrary
from combine_score import batches,PHASES
from extended_score import selection_batches

@torch.inference_mode()
def run(roles):
    device();lib=AugmentedLibrary()
    path=ROOT.parent/'signed/mixed_source'
    sys.path.insert(0,str(path));sys.path.insert(1,str(path.parent))
    from field import MixedField
    model=MixedField('signed').cuda().eval();model.load_state_dict(torch.load(path/'mixed_signed_42_1500.pt',map_location='cuda')['weights'])
    for role in roles:
        out=[]
        for x,b,v,y,rows,_ in (selection_batches() if role=='sim_validation' else batches(role)):
            x,b,v,y=(q.cuda() for q in (x,b,v,y));a,_,_=lib(x,b,v)
            h,e,q,s=(a[:,:,k] for k in (8,9,10,11))
            z,c,d,*_=model(x,q,h,e,s,True)
            dims=(1,2,3,4)
            for name,bank in [('four',a[:,:,[8,9,10,11]]),('twelve',a)]:
                bot=bank.min(2).values;top=bank.max(2).values
                clamp=lambda w:torch.minimum(torch.maximum(w,bot),top)
                pred=clamp(z);oracle=clamp(y);distance=z-pred
                # Improvement apportioned exactly by the legal output interval crossing.
                outside=(z<bot)|(z>top);gain=(y-c).square()-(y-z).square()
                mse=lambda u,w:(u-w).square().mean(dims)
                dyn=lambda w: w-w.mean(2,keepdim=True)
                measures=dict(actual=mse(z,y),center=mse(c,y),clamped=mse(pred,y),oracle=mse(oracle,y),
                              clamped_dynamic=mse(dyn(pred),dyn(y)),actual_dynamic=mse(dyn(z),dyn(y)),
                              outside_fraction=outside.float().mean(dims),target_outside_fraction=((y<bot)|(y>top)).float().mean(dims),
                              outside_squared_distance=distance.square().mean(dims),net_from_outside=(gain*outside).mean(dims),
                              net_from_inside=(gain*~outside).mean(dims),net_total=gain.mean(dims))
                for row,vs in zip(rows,torch.stack(list(measures.values()),-1).cpu().tolist()):
                    out.append(dict(**row,bank=name,**dict(zip(measures,vs))))
        df=pd.DataFrame(out);df.to_csv(ROOT/f'hull_{role}_windows.csv.gz',index=False)
        summ=df[df.unique].groupby(['split','file','bank'])[list(measures)].mean().groupby(['split','bank']).mean().reset_index()
        summ['clamp_rate']=100*(1-summ.clamped/summ.actual);summ['outside_gain_share']=summ.net_from_outside/summ.net_total
        summ.to_csv(ROOT/f'hull_{role}_unique.csv',index=False);print(role,len(out),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('roles',nargs='+',choices=[*PHASES,'sim_validation']);run(ap.parse_args().roles)
