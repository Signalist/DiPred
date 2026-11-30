"""Generate full policies from prefixes before scoring separate measurement files."""
import argparse
import json
import numpy as np
import torch
from flow import Native
from spatial_subspace.common import Background
from residual_evolution.score import window_stats
from long_piv import backbone
from long_piv.equal_energy import pair
from .data import OUT,WEIGHTS,dataset,array,save
from .center import issue
from .policy import Memory,load_bank,deploy
from . import adapt,defect

COMMON=('common_center','common_minus','common_fp_plus','common_fp_minus','common_fp_energy')
CHEAP=('initial_mean','last','climate','clock')
DIRECT={'adapt_alone':'ordered','harmonic':'clock','level_alone':'level'}
ADAPT_SURGERY={'reverse_prefix':('reverse_prefix','ordered'),'shuffle_prefix':('shuffle_prefix','ordered'),
               'same_level':('level','ordered'),'same_clock':('clock','ordered'),'same_sym':('sym','ordered'),
               'nofeedback':('ordered','ordered'),'reset':('ordered','ordered'),'same_hold':('sym','ordered'),
               **{a:('ordered',a) for a in ('within_reverse','within_shuffle','block','locked','signminus','unconditional')}}
DEV_ARMS=('native','archive','unrolled','ls4',*CHEAP,'state','fixed','lead','hold','noangle','blend','single','shufflefit')
SURGERY={'same_hold':'hold','within_reverse':'reverse','within_shuffle':'shuffle','reset':'reset','block':'block',
         'locked':'locked','onlyangle':'onlyangle','same_noangle':'noangle','signminus':'signminus','fullspace':'fullspace',
         'unconditional':'ordered'}
PRIMARY=('mean200','tail200')
PLANE_METRICS=('plane_mse','outside_mse','plane_radius_loss','plane_angle_loss','plane_cosine')
METRICS=('mse','mean_error','fluct_error','pred_energy','true_energy','phase','loc_tv','jump_mse','lag1_pred','lag1_true','increment_mse')

def knobs(name,seed):
    cfg=json.loads((WEIGHTS/f'{name}_{seed}.json').read_text())
    return torch.tensor(cfg['weights'],device='cuda'),cfg['arch'],cfg['setting']

class Forecast:
    def __init__(self,model,seed,arms,selected=None):
        self.model=model;self.arms=arms;self.selected=selected
        self.bank=load_bank()
        self.cal=json.loads((WEIGHTS/'clock.json').read_text())
        if model=='dipred':
            self.native=Native()
            self.speed=Background().templates.speed.median()
        else:
            self.native=backbone.load('cylinder' if model=='fno' else 'naca',seed)
        self.kcenter={n:torch.tensor(k,device='cuda') for n,k in json.loads((WEIGHTS/f'center_{seed}.json').read_text()).items()}
        self.methods={};self.adapted={};self.defects={}
        self.ainfo=adapt.tensors() if (any(a in adapt.MODES or a in defect.MODES or a in DIRECT for a in arms) or selected in adapt.MODES or selected in defect.MODES) else None
        if 'legacy_center' in arms:
            from residual_evolution.intervention import Intervention
            self.bg=Background();self.legacy=Intervention('plus',seed)
        for a in arms:
            if a in self.kcenter or a in CHEAP or a in DIRECT or a=='legacy_center':continue
            if a in defect.MODES or (selected in defect.MODES and (a in ADAPT_SURGERY or a in ('no_anomaly','no_defect'))):
                cfg=json.loads((WEIGHTS/f'{a if a in defect.MODES else selected}_{seed}.json').read_text())
                kind,action=ADAPT_SURGERY.get(a,(cfg['kind'],a if a in ('no_anomaly','no_defect') else 'ordered'))
                self.defects[a]=(torch.tensor(cfg['weights'],device='cuda'),kind,cfg['setting'],action)
                continue
            if a in adapt.MODES or (selected in adapt.MODES and a in ADAPT_SURGERY):
                cfg=json.loads((WEIGHTS/f'{a if a in adapt.MODES else selected}_{seed}.json').read_text())
                kind,action=ADAPT_SURGERY.get(a,(cfg['kind'],'ordered'))
                self.adapted[a]=(torch.tensor(cfg['weights'],device='cuda'),kind,cfg['setting'],action)
                continue
            key=selected if a in SURGERY else a
            k,v,s=knobs(key,seed)
            self.methods[a]=(k,SURGERY.get(a,v),s)
    @torch.no_grad()
    def rollout(self,x,horizon,exclude=None,with_common=False):
        m=Memory(x,self.bank,self.cal,exclude)
        self.metric_plane=m.basis[:,0].contiguous()
        self.metric_reference=m.mean[:,0]*m.speed[:,None]
        gain=self.speed/x.square().sum(1,keepdim=True).mean((2,3,4),keepdim=True).sqrt() if self.model=='dipred' else 1.
        predarms=[a for a in self.arms if a not in CHEAP and a not in DIRECT]
        if 'legacy_center' in self.arms:
            obs=x*gain;legacy_mu=self.bg.memory(obs);self.legacy.initialize(obs,legacy_mu,horizon)
        kinds=sorted({c[1] for c in (*self.adapted.values(),*self.defects.values())}|{DIRECT[a] for a in self.arms if a in DIRECT})
        plan=adapt.Plan(x,self.ainfo,horizon,exclude,kinds) if kinds else None
        h={a:x for a in predarms}
        active=list(self.arms)+(list(COMMON) if with_common else [])
        releases={a:[] for a in active};diag=[];audit=[]
        for t in range(0,horizon,20):
            joined=torch.cat([h[a] for a in predarms])
            if self.model=='dipred': joined=joined*gain.repeat(len(predarms),1,1,1,1)
            bs=torch.cat([self.native(bl.contiguous()) for bl in joined.split(18)]).split(len(x))
            mus=x.mean(2,keepdim=True)
            shadow={}
            for kind in {v[1] for v in self.defects.values()}:
                prev=plan.paths[kind][:,:,t-20:t] if t else (mus.expand_as(x) if kind=='sym' else plan.prefix_reference)
                shadow[kind]=self.native((prev*gain).contiguous())/gain
            for arm,b in zip(predarms,bs):
                b=b/gain
                if arm=='legacy_center':
                    hist=h[arm]*gain;raw=b*gain
                    bg=self.bg.correction(obs,hist,raw,t,legacy_mu)
                    center=self.legacy.components(obs,hist,raw,t,legacy_mu,bg)[0]
                    v=(raw+center)/gain
                elif arm in self.kcenter:
                    v=b if arm=='native' else issue(b,mus,self.kcenter[arm],t)
                else:
                    if arm in self.defects:
                        k,kind,setting,action=self.defects[arm];sh=shadow[kind]
                        ref=plan.paths[kind][:,:,t:t+20]
                        if arm=='reset' and t:
                            sub=adapt.Plan(h[arm],self.ainfo,20,exclude,[kind])
                            sh=self.native((sub.prefix_reference*gain).contiguous())/gain;ref=sub.paths[kind]
                        v,c,d,g=defect.step(b,sh,ref,plan.basis,plan.unit,plan.misfit,plan.support,k,t,setting,action)
                    elif arm in self.adapted:
                        k,kind,setting,action=self.adapted[arm]
                        if arm=='reset' and t:
                            sub=adapt.Plan(h[arm],self.ainfo,20,exclude,[kind])
                            ref=sub.paths[kind]
                        else:ref=plan.paths[kind][:,:,t:t+20]
                        v,c,d,g=adapt.correct(b,ref,plan.basis,plan.unit,plan.misfit,plan.spread,plan.support,
                                             k,t,setting,action,True)
                    else:
                        k,kind,setting=self.methods[arm]
                        v,c,d,g=deploy(m,b,h[arm],t,k,kind,setting,guard=arm!='unconditional',detail=True)
                    if with_common and arm==self.selected:
                        p,q,e,valid=pair(c,d)
                        denom=x.double().square().mean((2,3,4)).clamp_min(1e-18)
                        dims=(2,3,4)
                        def energy(f):return (f-f.mean(2,keepdim=True)).square().mean(dims)
                        mean=((p-q).mean(2).square().mean((2,3))/denom).sqrt()
                        en=(energy(p)-energy(q)).abs()/denom
                        match=(energy(p)-energy(e)).abs()/denom
                        audit.append(torch.stack([mean.max(1).values,en.max(1).values,
                             torch.where(valid,match,torch.zeros_like(match)).max(1).values,valid.sum(1).double()],1).cpu())
                        for n,f in zip(COMMON,(c,c-d,p,q,e)):releases[n].append(f.cpu())
                        diag.append(torch.cat([g,m.misfit[:,None],m.support[:,None]],1).cpu())
                open_arm=arm=='nofeedback' or (arm in self.adapted and self.adapted[arm][2]=='open')
                h[arm]=b.contiguous() if open_arm else v.contiguous()
                releases[arm].append(v.cpu())
            for a in self.arms:
                if a in DIRECT:
                    releases[a].append(plan.paths[DIRECT[a]][:,:,t:t+20].cpu())
                elif a in CHEAP:
                    v={'initial_mean':mus,'last':x[:,:,-1:],'climate':m.ref}.get(a)
                    v=m.alone(t) if a=='clock' else v.expand_as(x)
                    releases[a].append(v.cpu())
        return releases,diag,audit

def score(x,y,frames,basis=None,reference=None):
    # Compute score tensors by ten windows. The first-frame boundary is the actual visible prefix.
    horizon=y.shape[2];names=list(frames);all_f=[];all_w=[]
    for a in names:
        forecasts=frames.pop(a)
        ww=[];ff=[];last=x[:,:,-1].cuda()
        for j in range(0,len(forecasts),10):
            seq=torch.stack(forecasts[j:j+10],1).cuda()
            n,k=seq.shape[:2];first=j*20
            target=y[:,:,first:first+20*k].reshape(n,2,k,20,32,64).transpose(1,2)
            pl=torch.cat([last[:,None],seq[:,:-1,:,-1]],1)
            tl=torch.cat([(x[:,:,-1].cuda() if j==0 else y[:,:,first-1])[:,None],target[:,:-1,:,-1]],1)
            p=seq.reshape(n*k,2,20,32,64);truth=target.reshape_as(p)
            met=window_stats(p,truth,pl.reshape(n*k,2,32,64),tl.reshape(n*k,2,32,64))
            if basis is not None:
                def coords(v):
                    f=v.transpose(1,2).reshape(n,k*20,-1)
                    return ((f-reference[:,None].to(f.dtype))@basis.to(f.dtype)).reshape(n*k,20,2)
                zp,zy=coords(p),coords(truth)
                ap,ay=zp.norm(dim=-1),zy.norm(dim=-1)
                plane=(zp-zy).square().sum(-1).mean(1)/4096
                rad=(ap-ay).square().mean(1)/4096
                coss=(zp*zy).sum((1,2))/(ap*ay).sum(1).clamp_min(1e-20)
                for key,val in zip(PLANE_METRICS,(plane,met['mse']-plane,rad,plane-rad,coss)):met[key]=val
            ww.append(torch.stack(list(met.values()),1).reshape(n,k,-1).cpu().numpy())
            ff.append((p-truth).square().mean((1,3,4)).reshape(n,k*20).cpu().numpy());last=seq[:,-1,:,-1]
        all_f.append(np.concatenate(ff,1));all_w.append(np.concatenate(ww,1))
    return np.stack(all_f,1),np.stack(all_w,1)

def run(role,model,seed,arms,selected=None,with_common=False):
    rows=dataset(role)
    if role.startswith('new_'):
        from .seal import verify
        frozen=verify()
        assert selected==frozen['selected'] and list(arms)==frozen['arms'][model]
    predictor=Forecast(model,seed,arms,selected)
    f=[];w=[];diag=[];aud=[]
    for j in range(0,len(rows),4):
        part=rows[j:j+4];x=array(part,'x')
        assert len({r['horizon'] for r in part})==1
        released,g,a=predictor.rollout(x,part[0]['horizon'],[r['file'] for r in part] if role=='fit' else None,with_common)
        y=array(part,'y')
        fs,ws=score(x,y,released,predictor.metric_plane,predictor.metric_reference);f.append(fs);w.append(ws)
        if g:
            diag.append(torch.stack(g,1).numpy());aud.append(torch.stack(a,1).numpy())
    tag=f'{role}_{model}_{seed}'
    if not role.startswith('new_'):
        if 'transport' in arms:tag+='_transport'
        elif 'adapt' in arms:tag+='_adapt'
    dest=OUT/f'scores_{tag}.npz'
    data=dict(files=np.array([r['file'] for r in rows]),start=np.array([r['start'] for r in rows]),
              re=np.array([r['re'] for r in rows]),arms=np.array(list(arms)+(list(COMMON) if with_common else [])),
              metrics=np.array(METRICS+PLANE_METRICS),frames=np.concatenate(f),windows=np.concatenate(w))
    if diag:
        data.update(gains=np.concatenate(diag),numeric=np.concatenate(aud))
    assert all(np.isfinite(data[n]).all() for n in ['frames','windows'])
    np.savez_compressed(dest,**data)
    print(tag,data['frames'].shape,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--role',default='dev');ap.add_argument('--model',default='fno')
    ap.add_argument('--seeds',nargs='+',type=int,default=[7,42,109]);ap.add_argument('--common',action='store_true');ap.add_argument('--adapt',action='store_true');ap.add_argument('--transport',action='store_true')
    args=ap.parse_args()
    if args.role.startswith('new_'):
        from .seal import verify
        cfg=verify();selected=cfg['selected'];arms=cfg['arms'][args.model]
    else:
        selected=None;arms=DEV_ARMS
        if args.transport:arms=('native','archive',*DIRECT,*defect.MODES)
        elif args.adapt:arms=('native','archive',*CHEAP,*DIRECT,*adapt.MODES)
    for seed in args.seeds:run(args.role,args.model,seed,arms,selected,args.common)
