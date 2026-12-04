"""Synchronous Open issue, immutable conditional snapshots, scoring only after every output is saved."""
import sys,time
import numpy as np
import pandas as pd
import torch
from .common import *
from .model import correction,pooled,ABOVE
from .train import restore
from .online import Online
from .library import Library
from .metrics import metrics,PARTS,SPEC

BASE=('Native','C0','always','map','mapOther','GF','hold','motion')
SWAP=('matched','trainPublic','domainPublic')
LEADS=('mse','reference','step_mse')


class History:
    def __init__(self):
        self.rows=[];self.last=None;self.pending=None

    def begin(self,h,b,t):
        if self.pending is not None:raise ValueError('expected revelation')
        if self.rows:
            assert torch.equal(h,self.last) and abs(t-self.rows[-1][2]-4)<2e-5
            mb,mr,source=self.rows[-1]
        else:mb=mr=torch.zeros_like(b);source=t
        v=torch.tensor([bool(self.rows)],device=b.device)
        self.pending=(h,b,t)
        return h,b,mb,mr,v,b.new_tensor([[source,t]])

    def bank(self,args):
        h,b,_,_,_,clock=args
        records=self.rows[::-1] or [(torch.zeros_like(b),torch.zeros_like(b),float(clock[0,1]))]
        bs=torch.stack([x[0] for x in records],1);ms=torch.stack([mean(x[1]) for x in records],1)
        times=b.new_tensor([[x[2] for x in records]])
        return bs,ms,times,torch.full_like(times,bool(self.rows),dtype=torch.bool)

    def reveal(self,y):
        if self.pending is None or y.shape!=self.pending[1].shape:raise ValueError('need 200 frames')
        _,b,t=self.pending
        self.rows.append((b,y-b,t));self.last=y[:,-1].clone();self.pending=None


def swap_args(args,library,file,k,kind):
    if not k:return args
    h,b,_,_,v,t=args;mb,m=library.pair(file,k,kind,b.device)
    return h,b,mb,m.expand_as(b),v,t


def compute(tag,nets,args,bank,base,ref,library,name,k,settings,online):
    h,b,mb,mr,valid,t=args
    if tag=='Native':return b,None
    if tag=='C0':return base,None
    if tag=='map':return ref,None
    if tag in ('hold','motion'):
        last=h[:,:,-1:];speed=(last-h[:,:,:1])/19 if tag=='motion' else torch.zeros_like(last)
        return w.blocked(last+speed*torch.arange(1,201,device=b.device)[None,None,:,None,None]),None
    if tag in ('always','GF','mapOther'):return base+predict_increment(nets[tag],*args),None
    if tag in SWAP:
        return base+predict_increment(nets['map'],*swap_args(args,library,name,k,tag)),None
    if tag.startswith('online_'):
        return online[tag[7:]].issue(args,base),None
    if tag in ('pool','uniform'):
        z,weights=pooled(nets['pool'],nets['map'],args,bank,uniform=tag=='uniform')
        return base+z,weights
    if tag=='joint':
        return ref+(correction(nets['extraMean'],args)+correction(nets[settings['best_dynamic']],args)),None
    if tag=='publicFit':args=swap_args(args,library,name,k,'trainPublic')
    return (ref if tag in ABOVE else base)+correction(nets[tag],args),None


def save_snapshot(folder,k,args):
    folder.mkdir(parents=True,exist_ok=True);p=folder/(str(k)+'.npz')
    h,b,mb,mr,v,t=args
    fields={'H':h,'B':b,'old_B':mb,'old_R':mr,'valid':v,'clock':t}
    if not p.exists():np.savez(p,**{key:x.cpu().numpy() for key,x in fields.items()})
    return w.digest(p)


@torch.no_grad()
def assess(role,seed,source,library,settings,lock,phase):
    (h,b,y),ids,_,timepoints=source
    net={a:restore(a,seed) for a in settings['arms']}
    net.update(map=chosen('map',seed),GF=chosen('GF',seed),always=restored('always',seed))
    assert all(w.digest(OUT/'fits'/a/str(seed)/'best.pt')==settings['weights'][f'{a}/{seed}'] for a in settings['arms'])
    which=w.read_json(OUT/'reference.json')['choice']['map']
    net['mapOther']=family('map','latest' if which=='mixed' else 'mixed',seed)
    c0=w.old_model('direct0',seed)
    arms=list(BASE)+list(SWAP)+settings['arms']
    if 'pool' in arms:arms.append('uniform')
    if settings['joint']:arms.append('joint')
    if phase=='A1':arms=['online_'+a for a in lock['choices']]
    out=OUT/'scores'/phase/role/str(seed);out.mkdir(parents=True,exist_ok=True)
    local=CACHE/'issued'/phase/role/str(seed);local.mkdir(parents=True,exist_ok=True)
    for name in dict.fromkeys(r[0] for r in ids):
        history=History();rows=[];parts=[];leads=[];freqs=[]
        online={a:Online(seed,a,*val) for a,val in lock['choices'].items()} if phase=='A1' else {}
        snapdir=CACHE/'conditions'/role/name
        indices=[i for i,r in enumerate(ids) if r[0]==name]
        final=local/(name+'.f32');tmp=final.with_suffix('.partial')
        with tmp.open('wb') as fout:
            for k,i in enumerate(indices):
                _,group,start,_=ids[i];assert start==200*k
                args=history.begin(h[i:i+1],b[i:i+1],float(timepoints[i]));bank=history.bank(args)
                base=args[1]+w.old_delta(c0,*args[:2]);ref=base+predict_increment(net['map'],*args)
                snap=save_snapshot(snapdir,k,args)
                offset={};pending=[];now=timepoints[i].item()
                current_hash=w.gpu_hash(args[1][0]);old_hash=w.gpu_hash(args[2][0]);map_hash=w.gpu_hash(mean(args[3])[0])
                for tag in arms:
                    w.sync();torch.cuda.reset_peak_memory_stats();mem=torch.cuda.memory_allocated();tic=time.perf_counter()
                    z,weights=compute(tag,net,args,bank,base,ref,library,name,k,settings,online)
                    w.sync();ms=1000*(time.perf_counter()-tic);peak=torch.cuda.max_memory_allocated()-mem
                    dst=z[0].cpu().contiguous();sha=w.array_hash(dst)
                    if sha not in offset:
                        offset[sha]=fout.tell()//(dst.numel()*4);fout.write(dst.numpy().tobytes())
                    donor=tag if tag in SWAP else 'trainPublic' if tag=='publicFit' else None
                    row=dict(file=name,cohort=cohort(role,group),k=k,seed=seed,arm=tag,start=start,issue=now,
                             current_B=current_hash,snapshot=snap,issued=sha,offset=offset[sha],infer_ms=ms,
                             peak_issue_bytes=peak,weights=' '.join(map(str,weights[0].tolist())) if weights is not None else '',
                             labels_before=200*k,steps_before=online[tag[7:]].steps if tag.startswith('online_') else 0)
                    if donor and k:
                        sb,sm=library.pair(name,k,donor,args[1].device)
                        row.update(source=library.registry[name]['donor']['file'] if donor=='matched' else donor,
                                   source_b=w.gpu_hash(sb[0]),source_map=w.gpu_hash(sm[0]),rms_map=float(sm.square().mean().sqrt()),
                                   own_rms_map=float(mean(args[3]).square().mean().sqrt()))
                    elif k and tag not in ('Native','C0','always','hold','motion'):
                        row.update(source=name,source_b=old_hash,source_map=map_hash)
                    if tag.startswith('online_'):
                        obj=online[tag[7:]]
                        checkpoint=CACHE/'adaptive'/role/str(seed)/name/tag/(str(k)+'.pt')
                        checkpoint.parent.mkdir(exist_ok=True,parents=True)
                        torch.save(dict(state=obj.state.detach().cpu(),head=obj.net.state_dict() if obj.mode!='state' else {},
                                        optimizer=obj.opt.state_dict(),steps=obj.steps),checkpoint)
                        row['adaptive_snapshot']=w.digest(checkpoint)
                    rows.append(row);pending.append(z)
                fout.flush()
                # All methods have issued byte-exact predictions. Only now read this target.
                truth=y[i:i+1]
                label=snapdir/(str(k)+'-label.npy')
                if not label.exists():np.save(label,truth.cpu().numpy())
                for j,(tag,z) in enumerate(zip(arms,pending)):
                    row=rows[len(rows)-len(arms)+j]
                    p,l,f=metrics(z,ref,args[1],truth,args[0])
                    parts.append(p);leads.append(l);freqs.append(f)
                    if tag.startswith('online_'):
                        obj=online[tag[7:]];w.sync();torch.cuda.reset_peak_memory_stats()
                        mem=torch.cuda.memory_allocated();tic=time.perf_counter();step=obj.reveal(truth);w.sync()
                        row.update(update_ms=(time.perf_counter()-tic)*1000,updated=step,steps_after=obj.steps,
                                   peak_update_bytes=torch.cuda.max_memory_allocated()-mem)
                        row['trainable'],row['adaptive_bytes']=obj.bytes()
                history.reveal(truth)
        tmp.replace(final)
        pd.DataFrame(rows).to_csv(out/(name+'.csv.gz'),index=False)
        np.savez_compressed(out/(name+'.npz'),parts=np.stack(parts),lead=np.stack(leads),spectrum=np.stack(freqs),
                            bands=list(BANDS),part_names=PARTS,lead_names=LEADS,spectrum_names=SPEC)
    print(phase,role,seed,'done',flush=True)


def main(phase):
    lock=w.read_json(OUT/'freeze.json');settings=w.read_json(OUT/'A0-freeze.json')
    assert lock['A0']==w.digest(OUT/'A0-freeze.json')
    for file,sha in lock['code'].items():assert w.digest(HERE/file)==sha
    if phase=='A1':assert (OUT/'A0-issued.json').exists()
    library=Library()
    for role in ROLES:
        src=stream(role)
        for s in SEEDS:assess(role,s,src,library,settings,lock,phase)
    w.save_json(OUT/(phase+'-issued.json'),dict(freeze=w.digest(OUT/'freeze.json'),phase=phase,roles=ROLES,seeds=SEEDS))


if __name__=='__main__':w.setup();main(sys.argv[1])
