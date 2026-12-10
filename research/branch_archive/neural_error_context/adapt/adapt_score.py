"""Score frozen local-support calibration; the allowlist excludes sealed settings."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from fit_state import device,load_split
from common import load,legal
from state_data import file_hash
from evaluate import metrics
from external_data import CACHE
from law import Law
from mean.mean_model import restore
from adapt_model import Context,Calibrator,ROOT,simple
from adapt_train import STUDY,SOURCEMAN,shifted
PHASES=('confirm','reserve','foil','settings','paired')
SEEDS=(42,7,109)
class Biv:
    def __init__(self):
        self.s=Law('separable');self.m=restore('biv',42,2250)
    def __call__(self,x,b,v):
        z=legal(x,b,v);return v+self.m.location(z,self.s.scale(z))

def issue_models(tags,only=None,seeds=None):
    nets={};ids={}
    for p in sorted(ROOT.glob('a_*.pt')):
        ck=torch.load(p,map_location='cpu')
        name=ck['arm'];suffix=p.stem.split(f"{ck['seed']}",1)[-1]
        if suffix not in tags or (only is not None and name not in only) or (seeds is not None and ck["seed"] not in seeds):continue
        if name.startswith('credit'):
            from credit import Credited
            m=Credited(name).cuda().eval()
        elif name.startswith('radius'):
            from radius_update import RadiusUpdate
            m=RadiusUpdate(name).cuda().eval()
        elif name.startswith('process'):
            from process import Process
            m=Process(name).cuda().eval()
        else:m=Calibrator(name).cuda().eval()
        m.load_state_dict(ck['weights']);nets[name+suffix,ck['seed']]=m
        ids[p.name]=file_hash(p)
    return nets,ids

def data(phase):
    if phase in ('source_selection','development','historical'):
        raw=load_split(phase);v=load(phase);assert raw['rows']==v['rows']
        for i in range(0,len(raw['rows']),6):
            sl=slice(i,i+6);meta=[dict(phase=phase,split=phase,domain='source',modality='source',group=r['re'],file=r['file'],origin=r['origin'],unique=True) for r in raw['rows'][sl]]
            dd={k:raw[k][sl].cuda() for k in ('x','b','y','simple','linear')};dd['v']=v['base'][sl].cuda()
            yield meta,dd
    elif phase in PHASES:
        li=pd.read_csv(STUDY/'field_file_lineage.csv').set_index(['phase','split','file'])
        for r in json.loads((STUDY/(phase+'_cache.json')).read_text())['records']:
            path=CACHE/phase/r['cache'];assert file_hash(path)==r['sha256']
            mod,dom=(r['domain'].split('_',1) if phase=='paired' else ('real',r['domain']))
            uniq=bool(li.loc[(phase,r['domain'],r['file']),'unique_content_in_sequence'])
            meta=[dict(phase=phase,split=r['domain'],domain=dom,modality=mod,group=r['group'],file=r['file'],origin=o,unique=uniq) for o in r['origins']]
            yield meta,torch.load(path,map_location='cuda')
    else:raise ValueError(phase)

def rows(meta,name,seed,z,y,v,h,fstats,out,leads,actual=None,all_bounds=None):
    met,line=metrics(z,y,v);ms=lambda x:x.square().mean((1,2,3,4))
    d=z-h;direction=v-h;w=(d*direction).mean((1,2,3,4))/ms(direction).clamp_min(1e-20)
    orth=z-h-w[:,None,None,None,None]*direction
    clip=torch.max(torch.minimum(h,v),torch.min(torch.maximum(h,v),z))
    met.update(dot_v=((z-v)*(y-v)).mean((1,2,3,4)),dot_h=(d*(y-h)).mean((1,2,3,4)),energy_h=ms(d),
        outside_power=ms(z-clip),outside_fraction=((z-clip).abs()>1e-7).float().mean((1,2,3,4)),outside_net=ms(y-clip)-ms(y-z),
        orthogonal_power=ms(orth),orthogonal_net=ms(y-(z-orth))-ms(y-z),backbone_projection=w,**fstats)
    if actual is not None:
        lower=torch.minimum(h,actual);upper=torch.maximum(h,actual);cc=torch.maximum(lower,torch.minimum(upper,z))
        met.update(issued_hull_outside=ms(z-cc),issued_hull_net=ms(y-cc)-ms(y-z),issued_hull_fraction=((z-cc).abs()>1e-7).float().mean((1,2,3,4)))
    if all_bounds is not None:
        lo,up=all_bounds;cc=torch.maximum(lo,torch.minimum(up,z))
        met.update(all_hull_outside=ms(z-cc),all_hull_net=ms(y-cc)-ms(y-z),all_hull_fraction=((z-cc).abs()>1e-7).float().mean((1,2,3,4)))
    val=torch.stack(list(met.values()),1).cpu().numpy();cur=line.cpu().numpy()
    for i,r in enumerate(meta):
        ident=dict(**r,arm=name,seed=seed)
        out.append(dict(**ident,**dict(zip(met,val[i]))));leads.extend(dict(**ident,lead=j+1,mse=e) for j,e in enumerate(cur[i]))

@torch.inference_mode()
def score(phase,en,ref,models,tag):
    out=[];leads=[]
    for meta,d in data(phase):
        x,b,v,y=[d[k] for k in ('x','b','v','y')];ctx=en.prepare(x);p=en.packed(x,b,v,ctx);m,s,diag,h,emp,eh,ev,v,b=p
        mix,aa=simple(p);corrh=s[:,:,None]*(eh[:,:,0]+eh[:,:,1]);corrv=s[:,:,None]*(ev[:,:,0]+ev[:,:,1])
        hh=(eh[:,:,(0,2)]+eh[:,:,(1,3)]).square().mean((1,2,3,4,5))
        vv=(ev[:,:,(0,2)]+ev[:,:,(1,3)]).square().mean((1,2,3,4,5))
        aux=dict(h_motion_risk=hh,v_motion_risk=vv)
        biv=ref(x,b,v);pbiv=en.packed(x,b,biv,ctx) if any('biv' in nm for nm,se in models) else None
        if any(nm.startswith('credit') for nm,se in models):
            from credit import local_credit
            observed_credit=local_credit(en.motion,x)
        if any(nm.startswith('radius') for nm,se in models):
            from anchor_probe import discrepancy,pred
            observed_anchor=discrepancy(en,x)
        baseline={'native':b,'simple':d['simple'],'linear':d['linear'],'strong':v,'biv':biv,'history':h,'empirical':emp,
            'mean':m.expand_as(x),'last':x[:,:,-1:].expand_as(x),'inverse_transition':mix,'simple_reg':mix+aa*corrv+(1-aa)*corrh,
            'simple_reg_q':v+corrv,'simple_reg_h':h+corrh}
        if pbiv is not None:
            fixed,weight=simple(pbiv);de=pbiv[6]
            baseline['inverse_transition_biv']=fixed
            baseline['simple_reg_biv']=fixed+weight*s[:,:,None]*(de[:,:,0]+de[:,:,1])+(1-weight)*corrh
        if any(nm.startswith('radius') for nm,se in models):
            baseline['support_reg_history']=pred(h,emp,observed_anchor)[0]
        # Labels restricted to this explicit diagnostic: best single scalar mixture per window.
        gap=v-h;coef=((y-h)*gap).mean((1,2,3,4))/gap.square().mean((1,2,3,4)).clamp_min(1e-20)
        baseline['oracle_convex_window']=h+gap*coef.clamp(0,1)[:,None,None,None,None]
        for nm,f in baseline.items():rows(meta,nm,0,f,y,v,h,aux,out,leads)
        fields=torch.stack((b,v,biv,h,emp));bounds=(fields.amin(0),fields.amax(0))
        for (nm,seed),model in models.items():
            packed=pbiv if '_biv' in nm else p
            if nm.endswith(('_hide','_natural')):packed=[*packed[:-1],packed[-2]]
            if nm.startswith('credit'):packed=[*packed,observed_credit]
            if nm.startswith('radius'):packed=[*packed,observed_anchor]
            z,g,delta=model(packed)
            rows(meta,nm,seed,z,y,v,h,dict(**aux,gate=g.mean((1,2,3,4)),signed_power=delta.square().mean((1,2,3,4))),out,leads,actual=packed[7],all_bounds=bounds)
    tab=pd.DataFrame(out);fr=pd.DataFrame(leads)
    tab.to_csv(ROOT/f'{phase}{tag}_windows.csv.gz',index=False);fr.to_csv(ROOT/f'{phase}{tag}_leads.csv.gz',index=False)
    print(phase,len(tab),flush=True)

def summary(phases,tag):
    win=pd.concat([pd.read_csv(ROOT/f'{ph}{tag}_windows.csv.gz') for ph in phases])
    cols=['mse','first','early','late','mean_field','within','lag1','lag4','fluct_corr','delta_power','dot_v','energy_h','dot_h','outside_fraction','outside_power','outside_net','orthogonal_power','orthogonal_net','backbone_projection','issued_hull_outside','issued_hull_net','issued_hull_fraction','all_hull_outside','all_hull_net','all_hull_fraction']
    ids=['phase','split','domain','modality','group','file','unique','arm','seed']
    files=win.groupby(ids)[cols].mean().reset_index();files.to_csv(ROOT/f'file_seed{tag}.csv.gz',index=False)
    m=files.groupby([k for k in ids if k!='seed'])[cols].mean().reset_index()
    full=m.groupby(['phase','split','arm'])[cols].mean().reset_index();full.to_csv(ROOT/f'domain_all{tag}.csv',index=False)
    tab=m[m.unique].groupby(['phase','split','arm'])[cols].mean().reset_index();tab.to_csv(ROOT/f'domain_unique{tag}.csv',index=False)
    pairs=[]
    for (phase,split),group in m[m.unique].groupby(['phase','split']):
        n_files=group.file.nunique();ix=np.random.default_rng(4801).integers(n_files,size=(4000,n_files))
        for metric in ['mse','first','early','late','within','lag1','lag4']:
            v=group.pivot(index='file',columns='arm',values=metric)
            boot={arm:v[arm].to_numpy()[ix].mean(1) for arm in v}
            for a in [k for k in v if k.startswith(('adapt','no_adapt','fixed','convex','boundary','process','project','mixed','credit','radius'))]:
                for b in ('empirical','history','strong','biv','inverse_transition','simple_reg','no_adapt','fixed','h_only','q_only','direct_y','convex','process','process_h','process_q','process_noadapt','process_biv','process_q_biv','process_noadapt_biv','credit_shared_biv','credit_source_biv','radius_noadapt_biv','radius_blind_biv','simple_reg_biv','inverse_transition_biv','support_reg_history'):
                    if b not in v or a==b:continue
                    aa,bb=v[a].to_numpy(),v[b].to_numpy()
                    lo,hi=np.quantile(100*(1-boot[a]/boot[b]),[.025,.975])
                    pairs.append(dict(phase=phase,split=split,metric=metric,arm=a,baseline=b,n=len(aa),wins=(aa<bb).sum(),candidate=aa.mean(),comparator=bb.mean(),gain=100*(1-aa.mean()/bb.mean()),lo=lo,hi=hi))
    pd.DataFrame(pairs).to_csv(ROOT/f'pairs{tag}.csv',index=False)
    print((tab[tab.arm.isin(['adapt','no_adapt','fixed','h_only','q_only','strong','history','empirical','biv','simple_reg','inverse_transition'])].pivot(index=['phase','split'],columns='arm',values='mse')*1e6).round(2).to_string(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--phases',nargs='+',default=['source_selection','development','historical',*PHASES]);ap.add_argument('--tag',default='');ap.add_argument('--tags',nargs='*',default=['']);ap.add_argument('--freeze',action='store_true');ap.add_argument('--only',nargs='+');ap.add_argument('--seeds',type=int,nargs='+');ap.add_argument('--summary',action='store_true');a=ap.parse_args();device()
    if a.summary:summary(a.phases,a.tag)
    else:
        mods,weights=issue_models(a.tags,a.only,a.seeds)
        if a.freeze:
            print('weights',weights.keys(),flush=True)
            (ROOT/f'freeze{a.tag}.json').write_text(json.dumps(dict(arms=weights,code={n:file_hash(ROOT/n) for n in ('motion.py','adapt_model.py','adapt_train.py','adapt_score.py','process.py','fit_process.py','fit_biv.py','credit.py','fit_credit.py','radius_update.py','fit_radius.py','anchor_probe.py','condition_probe.py','adapt_issue.py')},source=file_hash(SOURCEMAN),motion=file_hash(ROOT/'motion.pt'),phase='source-only selection, old 5 evaluation',
                old_data={k:file_hash(STUDY/f'{k}_cache.json') for k in PHASES}),indent=2)+'\n')
        ctx=Context();ref=Biv()
        for phase in a.phases:score(phase,ctx,ref,mods,a.tag)
        summary(a.phases,a.tag)
