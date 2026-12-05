"""Measure all twenty leads and check if corrections outside the available forecast span help."""
import argparse,json
import pandas as pd
import numpy as np
from paths import HERE,TRANSFER
import torch
from issue_signed import load_net
from history import features,risk_logits
from readout_parts import restore_parts
from physical_metrics import rows as physical
from external_data import CACHE
from state_data import file_hash
from fit_state import device
from law import Law
from mean.mean_model import restore
from common import legal

def support_span(h,q,issued,delta,y,p):
    # Per-example, per-lead and per-component over physical sites. Posthoc projection
    # onto existing field directions (these span coefficients use p but no truth).
    dirs=torch.cat([q[:,:,None]-h[:,:,None],issued-h[:,:,None]],2).movedim(2,3)
    A=dirs.flatten(-2).double();a=delta.flatten(-2).double()[...,None];g=A@A.transpose(-1,-2);b=A@a
    c=torch.linalg.pinv(g,rtol=1.e-8,hermitian=True)@b
    proj=(A.transpose(-1,-2)@c).squeeze(-1).reshape_as(delta).float()
    remainder=delta-proj;projected=h+proj
    eligible=torch.cat((issued,q[:,:,None],h[:,:,None]),2)
    clipped=torch.minimum(eligible.amax(2),torch.maximum(eligible.amin(2),p))
    mean=lambda v:v.flatten(1).mean(1)
    return torch.stack([mean(delta.square()),mean(remainder.square()),mean((y-projected)*remainder),mean((y-projected).square()),
                        mean((y-clipped).square()),mean((p-clipped).square()),mean((p!=clipped).float())],1)
@torch.inference_mode()
def run(registry):
    lock=json.loads((HERE/registry).read_text());nets={n:load_net(n,registry) for n in lock['models']};hist=restore_parts('learned_risk',42);loc=restore('biv',42,2250);sigma=Law('separable');out=[];diagnostics=[];members=[]
    line=pd.read_csv(TRANSFER/'field_file_lineage.csv');line=line.set_index(['phase','split','file'])
    for phase in lock['allowed_panels']:
        manifest=TRANSFER/(phase+'_cache.json')
        for rec in json.loads(manifest.read_text())['records']:
            p=CACHE/phase/rec['cache'];assert file_hash(p)==rec['sha256'];d=torch.load(p,map_location='cuda');x,b,v,y=[d[a] for a in ('x','b','v','y')];z=legal(x,b,v);q=v+loc.location(z,sigma.scale(z));f=features(x);h=hist.from_features(f)
            xx,s,m,expert,risk=f;ex=m[:,:,None]+s[:,:,None,None]*expert;emp=m+s[:,:,None]*(risk_logits(risk).softmax(2)*expert).sum(2)
            raw_fields=dict(native=b,strong=v,biv=q,history=h,empirical=emp,mean=m.expand_as(x),last=x[:,:,-1:].expand_as(x),simple_released=d['simple'],linear=d['linear'])
            is_unique=bool(line.loc[(phase,rec['domain'],rec['file'])].unique_content_in_sequence);rows=[dict(phase=phase,domain=rec['domain'],group=rec['group'],file=rec['file'],origin=o,unique=is_unique) for o in rec['origins']]
            extra=next((net.proxy(x) for net in nets.values() if hasattr(net,'proxy')),None)
            if extra is not None:raw_fields['learned_proxy']=extra
            for tag,n in nets.items():
                pred,c,dy,w,state=n(x,q,h,True);raw_fields[tag]=pred
                available=torch.cat([ex,extra[:,:,None]],2) if hasattr(n,'proxy') else ex
                P=support_span(h,q,available,pred-h,y,pred);mean=lambda a:a.flatten(1).mean(1)
                vct=torch.stack([mean((c-y).square()),mean(dy.square()),mean((y-c)*dy),mean(w),mean((pred-y).square())],1)
                vals=torch.cat([P,vct],1).cpu().tolist()
                for rec0,vs in zip(rows,vals):diagnostics.append(dict(**rec0,arm=tag,**dict(zip(('delta_energy','nonspan_energy','nonspan_dot','projected_mse','clipped_mse','outside_hull_energy','outside_hull_fraction','gate_mse','neural_energy','neural_dot','mean_trust','mse'),vs))))
            for tag,val in raw_fields.items():out+=physical(rows,tag,val,y,h)
        print('scored',registry,phase,len(out),flush=True)
    prefix=registry.split('_freeze')[0]
    out=pd.DataFrame(out);out.to_csv(HERE/(prefix+'_leads.csv.gz'),index=False);pd.DataFrame(diagnostics).to_csv(HERE/(prefix+'_alignment.csv.gz'),index=False)
    for fld,df in [('unique',out[out.unique]),('all',out)]:
        s=df.groupby(['phase','domain','arm','file']).mean(numeric_only=True).reset_index();s.to_csv(HERE/(prefix+'_'+fld+'_files.csv.gz'),index=False);s.groupby(['phase','domain','arm']).mean(numeric_only=True).to_csv(HERE/(prefix+'_'+fld+'_scores.csv'))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('registry',nargs='?',default='e1_freeze.json');device();run(ap.parse_args().registry)
