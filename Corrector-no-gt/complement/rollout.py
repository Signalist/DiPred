"""Autonomous deployment from twenty observed frames with optional early termination of neural calls."""
import json
import numpy as np
import torch
from conditional_rollout.adapt import correct
from conditional_rollout.data import WEIGHTS as OLD, OUT as OLD_OUT
from conditional_rollout.policy import stage
from conditional_rollout.memory import flatten
from .data import WEIGHTS
from .references import Native,Reference
from .forks import default_gain,move,scalar,ACTIONS
from .policy import orderless_descriptors,descriptors,risk_features,coefficients,correction,old_weights,expand
from .residual import band
from . import preview

def load(path):
    return json.loads(path.read_text())

def transition(j,plan):
    p,m=plan
    return min(1.,max(0.,(j-p+1)/(m+1)))

def fixed_selection(kind,domain):
    f=WEIGHTS/f'{domain}_handoff.json'
    return load(f) if f.exists() else dict(hard=[2,0],smooth=[1,4])

PURE=('reference','cheap','analog','prefixlevel','climate')
MEM=('prefix','mean','ordered','reversed','readout','shuffled','orderless')
CROSS=('own_state','own_open','own_value')

class Runner:
    def __init__(self,kind,domain,seed,cal=None):
        self.kind=kind;self.domain=domain;self.seed=seed
        self.native=Native(kind,seed);self.ref=Reference(domain);self.k=old_weights(seed)
        self.cal=cal or domain
        self.hand=fixed_selection(kind,domain)
        self.fork=load(WEIGHTS/f'fork_{self.cal}_{seed}.json')
        self.own=self.fork
        if kind in ('dipred','airfoil'):
            self.own=load(WEIGHTS/f'fork_{kind}_{seed}.json')
        self.mem=load(WEIGHTS/f'residual_{self.cal}_{seed}.json')
        self.previews={}
        self.knobs=load(OLD_OUT/f'gate_source_fit_{seed}.json')
        self.open=torch.tensor(load(OLD/f'openfit_{seed}.json')['weights'],device='cuda')

    @torch.inference_mode()
    def windows(self,x,steps,arms,names=None,ctx=None):
        if x.ndim!=5 or x.shape[1:]!=(2,20,32,64) or not (0<steps<=1200 and steps%20==0):
            raise ValueError('Expected N x 2 x 20 x 32 x 64 and a positive multiple of 20 up to 1200')
        ref=ctx if ctx is not None else self.ref.build(x,steps,names)
        scale=self.native.scale(x);hist={a:x for a in arms}
        features=None
        preview_arms=[a for a in arms if a.startswith('pod_') or a.startswith('ownpod_')]
        if preview_arms:
            U=self.ref.library['basis'][:,:preview.WIDTH].contiguous()
            for a in preview_arms:
                which=self.kind if a.startswith('ownpod_') else self.cal
                if which not in self.previews:
                    with np.load(WEIGHTS/f'preview_{which}_{self.seed}.npz') as saved:
                        self.previews[which]={k:x.new_tensor(saved[k]) for k in saved.files}
            innovations=[];pv=None
        for t in range(0,steps,20):
            j=t//20
            r=ref['R'][:,:,t:t+20]
            plans={a:(self.hand['hard'] if a=='hard' else self.hand['smooth']) for a in arms}
            for a in arms:
                if a.startswith('schedule_'):plans[a]=tuple(int(i) for i in a.split('_')[1:])
            scheduled={a for a in arms if a in ('hard','smooth','smoothopen','reset','prefix_smooth','withinshuffle')+MEM or a.startswith('schedule_') or a in preview_arms}
            calls={a:a not in PURE and (a not in scheduled or transition(j,plans[a])<1) for a in arms}
            for a in ('readout',):
                if a in arms:calls[a]=t==0
            # Reuse identical histories to make joint evaluation cheap. Counts refer to separate policies.
            live=[a for a in arms if calls[a]]
            unique={hist[a].data_ptr():hist[a] for a in live}
            cache={}
            if unique:
                items=list(unique)
                states=torch.cat(list(unique.values()))
                repeated=scale.repeat(len(items),1,1,1,1)
                v=torch.cat([self.native(vp,sp) for vp,sp in zip(states.split(36),repeated.split(36))])
                cache=dict(zip(items,v.split(len(x))))
            if t==0 and cache:
                first_b=next(iter(cache.values()))
                if any(a in MEM for a in arms):
                    features,off,slope=descriptors(x,ref,first_b)
                    rr0=ref['R'][:,:,:20]
                    rev,roff,rslope=descriptors(x,ref,rr0+(first_b-rr0).flip(2))
                    if 'orderless' in arms:
                        unordered,uo,us=orderless_descriptors(x,ref,first_b)
            if preview_arms:
                a0=preview_arms[0]
                if calls[a0]:
                    bb=cache[hist[a0].data_ptr()]
                    innovations.append(preview.projected(bb-r,ref,U))
                    if j+1==sum(self.hand['smooth']):
                        pv=preview.features(x,ref,U,innovations)
            outputs={};detail={};self.probe=None;self.pod_probe=None
            for a in arms:
                b=cache.get(hist[a].data_ptr()) if calls[a] else None
                rr=r
                g=torch.zeros_like(ref['unit'])
                if a in PURE:
                    key={'reference':'R','cheap':'cheap','analog':'analog','prefixlevel':'level','climate':'sym'}[a]
                    v=ref[key][:,:,t:t+20];g=g+1
                elif a=='native':v=b
                elif a in scheduled:
                    weight=transition(j,plans[a])
                    if a=='prefix_smooth':rr=ref['level'][:,:,t:t+20]
                    if a=='reset' and t:
                        # One independent new initialization from predicted history on every block.
                        rr=self.ref.build(hist[a],20)['R']
                    if a in MEM:
                        mode={'readout':'ordered','reversed':'ordered','shuffled':'ordered'}.get(a,a)
                        feat,oo,ss=(rev,roff,rslope) if a=='reversed' else (features,off,slope)
                        m=self.mem[mode]['model'][band(t)]
                        if a=='orderless':
                            d=correction(unordered,ref,uo,us,m,'ordered',t)
                        else:d=correction(feat[mode],ref,oo,ss,m,mode,t)
                        if a=='shuffled':d=d[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
                        rr=rr+d
                        if a=='readout':weight=1.
                    if a in preview_arms and weight==1:
                        which=self.kind if a.startswith('ownpod_') else self.cal
                        mode=a.split('_',1)[1]
                        base_mode='ordered' if mode in ('permute','flip','meanfield') else mode
                        f=pv[base_mode]
                        if mode=='flip':
                            copied=list(innovations)
                            copied=[v.flip(1) for v in copied[::-1]]
                            f=preview.features(x,ref,U,copied)['ordered']
                        d=preview.deploy(f,self.previews[which],base_mode,j,U,ref)
                        if mode=='permute':d=d[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
                        if mode=='meanfield':d=d.mean(2,keepdim=True)
                        if a=='pod_ordered':self.pod_probe=(rr,d)
                        rr=rr+d
                    g=g+weight
                    v=rr if weight==1 else move(b,rr,g)
                    if a=='ordered':
                        self.probe=(v-g[:,None,None,None,None]*d,g[:,None,None,None,None]*d)
                    if a=='withinshuffle':
                        anchor=b if b is not None else hist[a][:,:,-1:]
                        d=v-anchor
                        v=anchor+d[:,:,[7,14,1,18,5,12,3,16,9,0,17,4,13,8,19,2,11,6,15,10]]
                else:
                    z=risk_features(ref,hist[a],b,r,t)
                    if a=='legacy':
                        g=default_gain(self.cal,ref,b,r,t,self.k)
                    elif a in ('fixed','lead') and self.cal=='station':
                        g=(self.knobs[a][0 if a=='fixed' else stage(t)]*ref['support']).clamp(-.5,1.25)
                    elif a in ('fixed','lead','state','own_state','own_open','open'):
                        m=self.own if a.startswith('own_') else self.fork
                        key='independent' if a in ('own_open','open') else 'closed_'+('state' if a=='own_state' else a)
                        g=scalar(m[key],z,t)
                    elif a=='oldopen':
                        v=correct(b,r,ref['basis'],ref['unit'],ref['misfit'],ref['spread'],ref['support'],self.open,t,'open')
                    elif a in ('value20','value100','valuelead','own_value','support'):
                        if a=='support':action=(ref['support']>=.5).long()*3
                        else:
                            m=self.own if a=='own_value' else self.fork
                            k='lead100' if a=='valuelead' else ('state20' if a=='value20' else 'state100')
                            model=m[k][stage(t)]
                            action=coefficients(z if len(model['mu']) else z[:,:0],model).argmin(1)
                        # Matched followup was the training rule of the source used to estimate value.
                        base=default_gain(self.cal,ref,b,r,t,self.k)
                        rates=torch.stack([g,g+.5,base,g+1],1)
                        g=rates.gather(1,action[:,None])[:,0]
                    else:raise KeyError(a)
                    if a!='oldopen':v=move(b,r,g)
                hist[a]=b if a in ('oldopen','open','own_open','smoothopen') and b is not None else v
                outputs[a]=v
                difference=flatten(b-r).square().mean((1,2)).sqrt()/ref['unit'] if b is not None else torch.full_like(g,float('nan'))
                detail[a]=(g,difference,calls[a])
            yield t,outputs,detail,ref

    @torch.inference_mode()
    def forecast(self,x,steps,arm):
        blocks=[d[arm] for _,d,_,_ in self.windows(x,steps,[arm])]
        return torch.cat(blocks,2)
