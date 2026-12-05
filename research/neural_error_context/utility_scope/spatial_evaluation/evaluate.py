"""Replay complete 20-frame forecasts against separately loaded, identity-checked physical labels."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import pandas as pd
import torch
from fit_state import device,restored,WEIGHTS
from issued import HERE as REV,stream,bundle,Library
from spatial_cycle import SpatialRepair,residual_image,center_net
from issue_reverse import read
from train_repair import load_reverse
from mix import ReverseMix,dirs
from observer_field import prepared,output,untile
from plain_comparator import PlainComparator
from physical_metrics import rows as physical
from state_data import OUT,UNIT,Native,load_one,predict_cached,file_hash

HERE=Path(__file__).resolve().parent
ARMS=('signed','absolute','none','mismatch','drift','history')
SOURCES=('source_selection','sim_validation','valid')
DEV=('well_confirmation','well_replication','seoul','convection','confirmation','replication','development','historical','confirm','reserve','foil','settings','paired')
KEYS=('domain','file','member','origin','rate')

def signature(row):return tuple(str(row.get(k,'')) for k in KEYS)
def grouped(role,n):
    bucket=[];rows=[];count=0
    for values,meta in stream(role):
        current={k:v for k,v in values.items() if k in ('x','y','b','v','linear','simple')}
        if bucket:assert set(bucket[0])==set(current),role
        count+=len(meta);bucket.append(current);rows.extend(meta)
        if count>=n:
            yield {k:torch.cat([d[k] for d in bucket]) for k in current},rows
            bucket=[];rows=[];count=0
    if rows:yield {k:torch.cat([d[k] for d in bucket]) for k in bucket[0]},rows

def fieldsha(t):return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()

class Suite:
    def __init__(self,seeds,steps,arms=ARMS,controls=True):
        self.spatial={};self.ids={};self.controls=controls
        for arm in arms:
            for sd in seeds:
                path=REV/f'spatial_{arm}_{sd}_{steps}.pt';obj=torch.load(path,map_location='cpu');curve=pd.read_csv(path.with_name(path.stem+'_curve.csv'));assert (obj['arm'],obj['seed'],obj['budget'])==(arm,sd,steps)
                assert len(curve)==steps+1 and int(curve.loc[curve.criterion.idxmin(),'step'])==obj['selected'];net=SpatialRepair(arm).cuda().eval().requires_grad_(False);net.load_state_dict(obj['weights']);self.spatial[arm,sd]=net;self.ids[path.name]=dict(sha=file_hash(path),selected=obj['selected'],budget=steps,parameters=sum(p.numel() for p in net.parameters()))
        self.rev=load_reverse('expanded');self.base=center_net('signed');self.hbase=center_net('history')
        if controls:
            self.direct=read('expanded','direct');self.old=read('expanded','signed');self.mix={k:ReverseMix('expanded',k) for k in ('logit','ridge')};self.plain=PlainComparator();self.simple=load_one('simple',42);self.sf=restored('simple_fit',42);self.native=Native();norm=json.loads((OUT/'cache.json').read_text())['normalization'];self.mean=torch.tensor(norm['mean'],device='cuda').view(1,2,1,1,1);self.sd=torch.tensor(norm['std'],device='cuda').view_as(self.mean)
            for p in [REV/f'expanded_{k}_42_1200.pt' for k in ('affine','hist_affine','direct','signed')]+[REV/'reverse_expanded.pt',WEIGHTS/'simple_fit_42_best.pt',WEIGHTS/'direct_long_42_best.pt',HERE.parent/'shadow_operator/strong/no_update_42_900.pt']+[HERE.parent/'reverse_review'/f'expanded_{k}.pt' for k in self.mix]: self.ids[p.name]={'sha':file_hash(p)}
    def __call__(self,x,z,obs):
        b=obs['b'];v=obs['v'];c=self.base(x,z);hc=self.hbase(x,z);a={}
        for mode in {k if k in ('history','drift') else 'signed' for k,s in self.spatial}:a[mode]=residual_image(x,z,self.rev,mode)
        result={'affine':c,'history_affine':hc,'native':b,'strong_direct':v,'fforma6':z[:,:,0]}
        for (k,s),m in self.spatial.items():result[f'spatial_{k}_{s}']=m(x,z,a[k if k in ('history','drift') else 'signed'],hc if k=='history' else c)
        if self.controls:
            result.update(fforma6=z[:,:,0],last=x[:,:,-1:].expand_as(b),mean=x.mean(2,True).expand_as(b),direct_seven=self.direct(x,z),plain_no_update=self.plain.from_fields(x,b,v))
            result['simple']=obs['simple'] if 'simple' in obs else predict_cached(self.simple,self.native,x,b)
            result['simple_refit']=b+UNIT*self.sf.encoder((x-self.mean)/self.sd,(b-self.mean)/self.sd)
            if 'linear' in obs: result['linear']=obs['linear']
            f,p,base=prepared(x,z,self.rev,'signed');result['direction_signed']=output(self.old,f,p,base);d=dirs(z)
            for k,m in self.mix.items():result[k]=base+untile((m.coeff(f)[...,None]*d).sum(-2))
        return result,c

@torch.inference_mode()
def evaluate(role,suite,tag,chunk,group=False):
    if role not in SOURCES+DEV:raise ValueError(role)
    metadata=REV/(role+'_identity.json');ref=bundle(role) if metadata.exists() else None
    lib=Library() if ref is None else None
    target=HERE/f'{role}_{tag}_leads.csv.gz';tmp=target.with_suffix('.part');ids=[];offset=0;t0=time.perf_counter();seen=set()
    with gzip.open(tmp,'wt') as out:
        for inputs,rows in (grouped(role,chunk) if group else stream(role)):
            for j in range(0,len(rows),chunk):
                sl=slice(j,min(j+chunk,len(rows)));rec=rows[sl];observed={k:value[sl].cuda() for k,value in inputs.items() if k in ('x','b','v','simple','linear')};x=observed['x'];y=inputs['y'][sl];n=len(x);a=slice(offset,offset+n)
                if ref is not None:
                    assert [signature(r) for r in rec]==[signature(r) for r in ref['rows'][a]];xx,zz,yy=ref['data'];assert torch.equal(inputs['x'][sl],xx[a]) and torch.equal(y,yy[a]);z=zz[a].cuda()
                else:z=lib(x,observed['b'],observed['v'])
                for j0,r in enumerate(rec):
                    key=signature(r);assert key not in seen,(role,key);seen.add(key);ids.append(dict(role=role,**{k:r.get(k,'') for k in KEYS},x_sha=fieldsha(inputs['x'][sl][j0]),y_sha=fieldsha(y[j0]),b_sha=fieldsha(inputs['b'][sl][j0]),v_sha=fieldsha(inputs['v'][sl][j0])))
                y=y.cuda();pred,c=suite(x,z,observed);outrows=[]
                for name,v in pred.items():
                    assert v.shape==y.shape and torch.isfinite(v).all(),name
                    outrows.extend(physical([dict(r,role=role) for r in rec],name,v,y,c))
                pd.DataFrame(outrows).to_csv(out,index=False,header=offset==0);offset+=n
    if ref is not None:assert len(ref['rows'])==offset
    tmp.replace(target);pd.DataFrame(ids).to_csv(HERE/f'{role}_{tag}_identity.csv.gz',index=False)
    info=dict(role=role,windows=offset,arms=sorted(pred),bundle=file_hash(metadata) if ref is not None else 'seven physical forecasts regenerated from original cached x,b,v',time_seconds=time.perf_counter()-t0,extra_native_calls=0,weights=suite.ids,batch_limit=chunk,joined_stream_batches=group);(HERE/f'{role}_{tag}.json').write_text(json.dumps(info,indent=2)+'\n');print(role,offset,len(pred),round(info['time_seconds'],1),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('roles',nargs='+',choices=SOURCES+DEV);a.add_argument('--seeds',nargs='+',type=int,default=[42]);a.add_argument('--steps',type=int,default=1200);a.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS);a.add_argument('--tag',default='base1200');a.add_argument('--chunk',type=int,default=4);a.add_argument('--spatial-only',action='store_true');a.add_argument('--group',action='store_true');a.add_argument('--skip-complete',action='store_true');cfg=a.parse_args();device();net=Suite(cfg.seeds,cfg.steps,cfg.arms,not cfg.spatial_only)
    for role in cfg.roles:
        if cfg.skip_complete and (HERE/f'{role}_{cfg.tag}.json').is_file():continue
        evaluate(role,net,cfg.tag,cfg.chunk,cfg.group)
