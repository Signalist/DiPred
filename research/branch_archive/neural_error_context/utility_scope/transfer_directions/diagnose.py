"""Retrospective bounded direction diagnostics over a genuine history-only spatial refit."""
import argparse
import sys
from pathlib import Path
import pandas as pd
import torch
HERE=Path(__file__).resolve().parent
SCOPE=HERE.parent
REV=SCOPE/'reverse_observer'
sys.path.insert(0,str(REV))
from issued import Library,bundle
from spatial_cycle import SpatialRepair,center_net,residual_image,hist_fields
from train_repair import load_reverse
from observer_field import tile
from fit_state import device

def reshape(x,scale):
    return x.reshape(len(x),1,-1).double() if scale=='window' else tile(x).reshape(len(x),160,512).double()

def diag(rows,y,h,fields,actions,role):
    out=[]
    for scale in ('window','local'):
        e=reshape(y-h,scale)
        ds=[reshape(fields[:,:,j]-h,scale) for j in range(4)]
        hist=torch.stack(ds,-2)
        gram=hist@hist.transpose(-2,-1)
        pinv=torch.linalg.pinv(gram,hermitian=True,rcond=1e-7)
        for name,raw in actions.items():
            d=reshape(raw,scale)
            projection=((d.unsqueeze(-2)@hist.transpose(-2,-1))@pinv@hist).squeeze(-2)
            for label,q in [('physical',d),('history_orthogonal',d-projection)]:
                en=q.square().mean(-1)
                align=(q*e).mean(-1)
                beta=align/en.clamp_min(1e-24)
                def gain(w):return 2*w*align-w.square()*en
                sym=gain(beta.clamp(-1,1));pos=gain(beta.clamp(0,1))
                predgain=2*align-en
                values=[e.square().mean((-2,-1)),en.mean(-1),align.mean(-1),predgain.mean(-1),sym.mean(-1),pos.mean(-1),((beta<0)*sym).mean(-1)]
                for r,v in zip(rows,torch.stack(values,-1).tolist()):
                    out.append(dict(r,role=role,scale=scale,action=name,component=label,**dict(zip(('base','energy','dot','unit_gain','oracle','positive_oracle','negative_share_numerator'),v))))
    return out

def stream(role):
    if role in ('meshgraphnets','ntnu'):
        from cohorts.ntnu.new_panel import iteration
        assert (REV/(role+'_point.csv.gz')).exists()
        bank=Library()
        for obs,y,rows in iteration(role):
            x,b,v=[obs[k].cuda() for k in ('x','b','v')]
            yield x,bank(x,b,v),y.cuda(),rows
    else:
        p=bundle(role);x,z,y=p['data']
        for i in range(0,len(x),4):
            sl=slice(i,i+4);yield x[sl].cuda(),z[sl].cuda(),y[sl].cuda(),p['rows'][sl]

@torch.no_grad()
def main(roles):
    device();rev=load_reverse('expanded')
    nets={};centers={}
    for arm in ('signed','history'):
        m=SpatialRepair(arm).cuda().eval()
        m.load_state_dict(torch.load(REV/f'spatial_{arm}_42_1200.pt',map_location='cpu')['weights'])
        nets[arm]=m;centers[arm]=center_net(arm)
    for role in roles:
        records=[]
        for x,z,y,rs in stream(role):
            null=hist_fields(z);img=residual_image(x,z,rev,'signed');hx=residual_image(x,null,rev,'signed')
            p=nets['signed'](x,z,img,centers['signed'](x,z))
            h=nets['history'](x,z,hx,centers['history'](x,z))
            cancel=nets['signed'](x,null,hx,centers['signed'](x,null))
            d=p-cancel
            actions={'full_minus_retrained_history':p-h,'same_weights_native_change':d,
                     'spatially_shifted_native_change':d.roll((8,16),(-2,-1)),
                     'alternate_history_center':centers['history'](x,z)-h}
            records.extend(diag(rs,y,h,z,actions,role))
        if not records:continue
        f=pd.DataFrame(records);f.to_csv(HERE/(role+'_windows.csv.gz'),index=False)
        cols=['base','energy','dot','unit_gain','oracle','positive_oracle','negative_share_numerator']
        key=['role','domain','scale','action','component']
        agg=f.groupby(key+['file'])[cols].mean().groupby(key).mean()
        for k in ('unit_gain','oracle','positive_oracle'):
            agg[k+'_pct']=100*agg[k]/agg.base
        agg['negative_oracle_pct']=100*agg.negative_share_numerator/agg.oracle
        agg.to_csv(HERE/(role+'_domains.csv'))
        print(role,len(f),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('roles',nargs='+');main(p.parse_args().roles)
