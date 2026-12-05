"""Issue immutable Open fields, then reveal one whole window and estimate the next state."""
import sys,time
import numpy as np
import pandas as pd
import torch
from research.feedback_components.online import Online
from .core import *
from .panels import stream
from .model import OutputLinear,identify
from .train import restore
from .fixed import Grid,update

BASE=('Native','C0','always','map','hold','motion')
FIXED=('cg','cgRidge','unregularized','grid','gridZero','gridSkip')
ADAM=('adam','adamSkip','head')
MODE={'cross':'cross','ordinary':'ordinary','cosa':'cosa','linear':'linear','noUpdate':'cross',
      'crossSkip':'cross','crossDonor':'cross','ordinaryCommon':'ordinary','crossCommon':'cross'}


def delta_field(value):
    return w.blocked(value.reshape(-1,200,2,32,64).transpose(1,2))*SCALE


def state_hash(z):return w.array_hash(z.detach().cpu().contiguous())


def cohort(role,group):
    return role+'_'+group if role in ('long','expanded','confirm') else role


def families(seed):
    cfg=w.read_json(OUT/'learned.json');r=cfg['rank']
    return {a:restore(a,r if a!='cosa' else 16,seed) for a in ('cross','ordinary','cosa')},cfg


@torch.no_grad()
def build_donors():
    registry=w.read_json(OUT/'registry.json')['pairs'];rows=[]
    folder=CACHE/'donor-states';folder.mkdir(parents=True,exist_ok=True)
    for seed in SEEDS:
        nets,cfg=families(seed);states={}
        for role in ('fit','donor'):
            p=Panel(role,seed,stream(role))
            for i,(name,grp,start,_) in enumerate(p.ids):
                if start>=600:continue
                file=('historical-'+name) if role=='fit' else name
                # Only the fields of this independent reference's revealed source are used.
                f=nets['cross'](*p.items(slice(i,i+1)))
                z=identify(f.gram(),f.rhs(p.e[i:i+1]),cfg['ridge']['cross']).float()
                states[file,start//200]=z.cpu()
                rows.append(dict(seed=seed,file=file,source_k=start//200,
                    source_issue=float(p.t[i]),reveal=float(p.t[i])+4,z=state_hash(z),H=w.gpu_hash(p.h[i]),B=w.gpu_hash(p.b[i])))
        for v in registry.values():
            key=v['donor']['group']+'-'+v['donor']['file']
            assert all((key,k) in states for k in range(3))
        torch.save(states,folder/(str(seed)+'.pt'))
    pd.DataFrame(rows).to_csv(OUT/'donor-states.csv.gz',index=False)
    print('donor states',len(rows),flush=True)


def ref_snapshot(folder,k,args):
    folder.mkdir(exist_ok=True,parents=True);p=folder/(str(k)+'.npz')
    if not p.exists():
        np.savez(p,**{name:v.cpu().numpy() for name,v in zip(('H','B','old_B','old_R','valid','clock'),args)})
    return w.digest(p)


def original_update(obj,truth,args,base):
    count=obj.reveal(truth)
    with torch.no_grad():fitted=base+obj._increment(args)
    return count,fitted


@torch.no_grad()
def assess(role,seed,src):
    (h,b,y),ids,_,times=src
    nets,cfg=families(seed);nets['linear']=OutputLinear(False).to(w.DEVICE)
    lam=w.read_json(OUT/'grid.json')['ridge'];grid=Grid()
    reg=w.read_json(OUT/'registry.json')['pairs']
    donors=torch.load(CACHE/'donor-states'/(str(seed)+'.pt'))
    base_net=w.old_model('direct0',seed);map_net=fc.chosen('map',seed);always=fc.restored('always',seed)
    rates=w.read_json(fc.OUT/'freeze.json')['choices']
    tags=BASE+ADAM+FIXED+tuple(MODE)
    dest=OUT/'scores'/role/str(seed);dest.mkdir(parents=True,exist_ok=True)
    local=CACHE/'issued'/role/str(seed);local.mkdir(parents=True,exist_ok=True)
    for name in dict.fromkeys(r[0] for r in ids):
        history=History();meta=[];parts=[];leads=[];freq=[]
        online={a:Online(seed,'head' if a=='head' else 'state',*rates['head' if a=='head' else 'state']) for a in ADAM}
        states={a:torch.zeros(1,64 if a in FIXED else nets[MODE[a]].rank,device=w.DEVICE,
                              dtype=torch.float64 if a in FIXED else torch.float32) for a in FIXED+tuple(MODE)}
        counts={a:0 for a in tags};indices=[i for i,r in enumerate(ids) if r[0]==name]
        folder=CACHE/'conditions'/role/name
        file=local/(name+'.f32');tmp=file.with_suffix('.partial')
        with tmp.open('wb') as sink:
            for k,i in enumerate(indices):
                _,group,start,_=ids[i];assert start==k*200
                args=history.begin(h[i:i+1],b[i:i+1],float(times[i]))
                base=args[1]+w.old_delta(base_net,*args[:2]);ref=base+predict_increment(map_net,*args)
                x,tm=feature(args,ref);ff=w.flat(ref).transpose(1,2).flatten(2)
                factors={};build_ms={}
                for method,net in nets.items():
                    w.sync();tic=time.perf_counter();factors[method]=net(x,tm,ff);w.sync()
                    build_ms[method]=1000*(time.perf_counter()-tic)
                snap=ref_snapshot(folder,k,args)
                before={};offsets={};zs=[]
                for tag in tags:
                    w.sync();tic=time.perf_counter()
                    if tag=='Native':z=args[1]
                    elif tag=='C0':z=base
                    elif tag=='always':z=base+predict_increment(always,*args)
                    elif tag=='map':z=ref
                    elif tag in ('hold','motion'):
                        last=args[0][:,:,-1:];slope=(last-args[0][:,:,:1])/19 if tag=='motion' else torch.zeros_like(last)
                        z=w.blocked(last+slope*torch.arange(1,201,device=w.DEVICE)[None,None,:,None,None])
                    elif tag in ADAM:z=online[tag].issue(args,base)
                    elif tag in FIXED:z=ref+delta_field(grid.apply(states[tag]))
                    else:z=ref+delta_field(factors[MODE[tag]].apply(states[tag]))
                    w.sync();ms=1000*(time.perf_counter()-tic)+build_ms.get(MODE.get(tag),0.)
                    value=z[0].cpu().contiguous();sha=w.array_hash(value)
                    if sha not in offsets:
                        offsets[sha]=sink.tell()//(value.numel()*4);sink.write(value.numpy().tobytes())
                    z0=states.get(tag)
                    if tag in ADAM:z0=online[tag].state.detach().clone().flatten()
                    if tag=='head':z0=torch.nn.utils.parameters_to_vector(online[tag].net.parameters()).detach().clone()
                    before[tag]=z0
                    row=dict(file=name,cohort=cohort(role,group),k=k,seed=seed,arm=tag,issue=float(times[i]),valid=k>0,
                             labels_before=200*k,updates_before=counts[tag],snapshot=snap,issued=sha,offset=offsets[sha],
                             state_before=state_hash(z0) if z0 is not None else '-',infer_ms=ms)
                    if tag=='crossDonor' and k:
                        dr=reg[name]['donor'];row['donor']=dr['group']+'-'+dr['file'];row['donor_source_k']=k-1
                    meta.append(row);zs.append(z)
                sink.flush()
                truth=y[i:i+1]
                lab=folder/(str(k)+'-label.npy')
                if not lab.exists():np.save(lab,truth.cpu().numpy())
                e=w.flat(truth-ref).transpose(1,2).flatten(2)/SCALE
                for j,(tag,z) in enumerate(zip(tags,zs)):
                    row=meta[len(meta)-len(tags)+j];p,l,fr=metrics(z,ref,args[1],truth,args[0])
                    parts.append(p);leads.append(l);freq.append(fr)
                    skip=k==0 and tag in ('adamSkip','gridSkip','crossSkip')
                    adapt=tag in ADAM+FIXED+tuple(MODE) and tag!='noUpdate' and not skip
                    if skip and tag=='adamSkip':online[tag].pending=None
                    if not adapt:continue
                    w.sync();tic=time.perf_counter();steps=1
                    if tag in ADAM:
                        obj=online[tag];n,fitted=original_update(obj,truth,args,base);steps=n;counts[tag]+=n
                        new=obj.state.detach().clone().flatten();param,sz=obj.bytes()
                        if tag=='head':new=torch.nn.utils.parameters_to_vector(obj.net.parameters()).detach()
                        row.update(adapt_params=param,adaptive_bytes=sz)
                    elif tag in FIXED:
                        hh=grid.rhs(e)[0]
                        new,iters,res=update(grid,hh,states[tag][0],tag,lam)
                        new=new[None];states[tag]=new;counts[tag]+=1;steps=iters
                        fitted=ref+delta_field(grid.apply(new));row['normal_residual']=res
                    else:
                        a=MODE[tag];f=factors[a]
                        if tag=='crossDonor' and k<3:
                            dr=reg[name]['donor'];donor=dr['group']+'-'+dr['file']
                            new=donors[donor,k].to(w.DEVICE)
                        elif tag=='crossDonor':
                            row['unused_terminal']=True;continue
                        else:
                            alpha=.1 if tag.endswith('Common') else cfg['ridge'][a]
                            new=identify(f.gram(),f.rhs(e),alpha).float()
                        states[tag]=new;counts[tag]+=1
                        fitted=ref+delta_field(f.apply(new))
                    w.sync();row['update_and_refit_ms']=1000*(time.perf_counter()-tic)
                    row['steps']=steps;row['updates_after']=counts[tag]
                    row['fit_after']=float((fitted-truth).double().square().mean())
                    row['state_change']=float((new-before[tag]).norm())
                    row['state_after']=state_hash(new)
                    if tag!='head':row['z_after']=' '.join(format(v,'.17g') for v in new.flatten().tolist())
                history.reveal(truth)
        tmp.replace(file)
        pd.DataFrame(meta).to_csv(dest/(name+'.csv.gz'),index=False)
        np.savez_compressed(dest/(name+'.npz'),parts=np.stack(parts),lead=np.stack(leads),spectrum=np.stack(freq),
                            bands=list(BANDS),part_names=PARTS,lead_names=['mse','reference','step_mse'],spectrum_names=SPEC)
    print('issued',role,seed,len(ids),flush=True)


if __name__=='__main__':
    w.setup()
    if sys.argv[1]=='donors':build_donors()
    else:
        lock=w.read_json(OUT/'freeze.json');assert lock['learned']==w.digest(OUT/'learned.json')
        for role in sys.argv[1:]:
            src=stream(role)
            for seed in SEEDS:assess(role,seed,src)
