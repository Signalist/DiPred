"""Commit entire forecasts on disk before slicing the next true window. Each model sees identical B."""
import copy
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
import torch
from .data import CACHE,CFG,HERE,OUT,RAW,Native,configure,digest,field,fingerprint,json,layout,panel_lock,records,write_json
from .model import draw_ensemble,selected
from .stream import Stream

class SharedRaw:
    def set(self,h,b):self.history,self.raw=h,b
    def __call__(self,h):
        if not torch.equal(h,self.history):raise ValueError('Backbone issue history mismatch')
        return self.raw

def save_csv(frame,path):
    tmp=path.with_name(path.name+'.tmp')
    frame.to_csv(tmp,index=False,float_format='%.10g',compression={'method':'gzip','compresslevel':2,'mtime':0})
    tmp.replace(path)

def metrics(preds,y,h,ref,limit):
    names=list(preds);p=torch.cat([preds[k] for k in names]).double()
    truth=y.double();e=truth-p
    m=e.mean(2,keepdim=True);v=e-m
    prev=torch.cat((torch.zeros_like(e[:,:,:1]),e),2)
    d=p-ref.double();r=truth-ref.double()
    dm=d.mean(2,keepdim=True);rm=r.mean(2,keepdim=True)
    spatial=lambda z:z.mean((-1,-2))
    shape=e.shape[:3]
    block=lambda z:spatial(z).expand(shape)
    freq=torch.fft.rfft(v,dim=2,norm='forward').abs().square()
    power=lambda lo,hi,nyq: (2*freq[:,:,lo:hi].sum(2,keepdim=True)-(freq[:,:,-1:] if nyq else 0))
    fields=dict(mse=spatial(e.square()),bias=spatial(e),mean_mse=block(m.square()),dynamic=spatial(v.square()),
        increment=spatial(prev.diff(dim=2).square()),pred_power=spatial((p-p.mean(2,keepdim=True)).square()),
        truth_power=block((truth-truth.mean(2,keepdim=True)).square()),A=spatial(2*r*d),Q=spatial(d.square()),
        A_mean=block(2*rm*dm),Q_mean=block(dm.square()),A_dyn=spatial(2*(r-rm)*(d-dm)),Q_dyn=spatial((d-dm).square()),
        corr_power=spatial((p-p[:1]).square()),low=block(power(1,4,False)),high=block(power(4,11,True)))
    peak=p.abs().amax((-1,-2))
    fields.update(peak=peak,failed=(~peak.isfinite())|(peak>limit))
    array=torch.stack([v.expand(shape) for v in fields.values()],-1).cpu().numpy().reshape(-1,len(fields))
    df=pd.DataFrame(array,columns=list(fields))
    df['model']=np.repeat(names,40);df['channel']=np.tile(np.repeat(['u','v'],20),len(names))
    df['lead']=np.tile(np.arange(1,21),2*len(names))
    return df

def conditions_diagnostic(h,previous,y,b):
    a=(h-previous).double();z=(y-b).double()
    rows=[]
    for label,x,t in [('same',a,z),('reset20to1',a[:,:,-1:],z[:,:,:1]),('inside19to20',a[:,:,-2:-1],a[:,:,-1:])]:
        raw_gap=(x-t).square().mean((-1,-2))
        prev_power=x.square().mean((-1,-2));target_power=t.square().mean((-1,-2))
        x=x-x.mean((-1,-2),keepdim=True);t=t-t.mean((-1,-2),keepdim=True)
        xy=(x*t).mean((-1,-2));xx=x.square().mean((-1,-2));yy=t.square().mean((-1,-2))
        corr=xy/(xx*yy).sqrt().clamp_min(1e-20)
        for c,ch in enumerate(('u','v')):
            for j,num in enumerate(corr[0,c].cpu().tolist()):
                rows.append(dict(relation=label,lead=j+1 if label=='same' else 1 if label.startswith('reset') else 20,channel=ch,pearson=num,
                                 field_difference=float(raw_gap[0,c,j]),history_power=float(prev_power[0,c,j]),
                                 next_power=float(target_power[0,c,j])))
    return rows

def run(role,phase,seed,options=None):
    with panel_lock(phase,role,seed):
        return _run(role,phase,seed,options)

def _run(role,phase,seed,options=None):
    if phase not in ('tune','online') or options is None:
        raise ValueError('Online options required; use fixed.py for stage I')
    lock=json.loads((OUT/'fixed-lock.json').read_text());K,D=lock['steps'],lock['draws']
    dest=OUT/'frames';dest.mkdir(exist_ok=True)
    path=dest/f'{phase}-{role}-{seed}.csv.gz'
    if path.exists():return
    configure();cache=SharedRaw()
    frozen={k:selected(k,seed) for k in ('direct','ts')}
    frames=[];receipts=[];updates=[]
    root=CACHE/'issued'/phase/role/str(seed);root.mkdir(parents=True,exist_ok=True)
    source_issues=pd.read_csv(OUT/f'issues-fixed-{role}-42.csv.gz').set_index(['file','window'])
    for row in records(role):
        fname=row['file'];origin,n=layout(role,row)
        with h5py.File(RAW/fname) as src:
            h=field(src,origin)[None].cuda()
            rate=np.diff(src['t'][origin:origin+20*(n+1)].reshape(-1))
            assert np.allclose(rate,.02,atol=3e-6,rtol=0)
            limit=100*h.abs().max().item()
            def create(k,draws=1,gain=0.,online=(0,0,1)):
                return Stream(h,fname,k,seed,K,draws,gain,online,native=cache,
                              model=None if online[0] else frozen.get(k),track_update=phase=='online')
            arms={'direct':create('direct')}
            arms['ts']=create('ts',D)
            for label,(k,opt) in options.items():arms[label]=create(k,D if k=='ts' else 1,online=opt)
            mirrors={label:copy.deepcopy(arms[label].model).eval().requires_grad_(False)
                     for label in options if phase=='online'}
            archive=None
            raw_archive=np.load(CACHE/'issued'/'fixed'/role/'42'/(fname+'.npy'),mmap_mode='r')
            for j in range(n):
                receipt=source_issues.loc[(fname,j+1)]
                assert fingerprint(h)==receipt.history
                b=torch.from_numpy(raw_archive[j,0].copy())[None].cuda()
                assert fingerprint(b)==receipt.raw
                cache.set(h,b)
                issued={name:s.predict() for name,s in arms.items()}
                preds={'raw':b,**{k:v.issued for k,v in issued.items()}}
                delta={'raw':torch.zeros_like(b),**{k:v.correction for k,v in issued.items()}}
                with torch.no_grad():
                    for label,mirror in mirrors.items():
                        arm=arms[label]
                        if arm.pre_update is None:shadow=issued[label].correction
                        else:
                            mirror.net.future.load_state_dict(arm.pre_update)
                            if arm.kind=='ts':
                                shadow=draw_ensemble(mirror,h,arm.previous,b,[fname],j,seed,D,K,0.).mean(0)
                            else:shadow=mirror.direct(h,arm.previous,b)
                        delta[arm.kind+'_no_last']=shadow
                        preds[arm.kind+'_no_last']=b+shadow
                # A single append-only row per window; b is the first stored field.
                if archive is None:
                    names=list(preds)
                    archive=np.lib.format.open_memmap(root/(fname+'.npy'),mode='w+',dtype='float32',
                                        shape=(n,len(names),2,20,32,64))
                    delta_archive=np.lib.format.open_memmap(root/(fname+'.delta.npy'),mode='w+',dtype='float32',
                                        shape=(n,len(names),2,20,32,64))
                array=torch.cat(list(preds.values())).detach().cpu()
                increments=torch.cat(list(delta.values())).detach().cpu()
                delta_archive[j]=increments.numpy();delta_archive.flush()
                archive[j]=array.numpy();archive.flush()
                receipts.append(dict(file=fname,window=j+1,start=origin+20*j,history=fingerprint(h),
                            raw=fingerprint(b),issued=fingerprint(array),correction=fingerprint(increments),methods=' '.join(names)))
                y=field(src,origin+20*(j+1))[None].cuda()
                for s in arms.values():s.reveal(y)
                f=metrics(preds,y,h,preds['direct'],limit)
                frames.append(f.assign(file=fname,group=row['group'],re=row['re'],aoa=row['aoa'],
                                       window=j+1,start=origin+20*j))
                h=y
            for name,s in arms.items():updates.extend(dict(v,model=name,file=fname) for v in s.update_log)
        print(phase,role,seed,fname,n,flush=True)
    label=f'{phase}-{role}-{seed}'
    save_csv(pd.DataFrame(receipts),OUT/f'issues-{label}.csv.gz')
    if updates:save_csv(pd.DataFrame(updates),OUT/f'updates-{label}.csv.gz')
    save_csv(pd.concat(frames,ignore_index=True),path)
