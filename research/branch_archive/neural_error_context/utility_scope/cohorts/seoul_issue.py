"""Issue the single laboratory file in physical m/s only after both forecast locks have been registered."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import torch
from panel_data import ROOT,verified,unique_write,file_hash,Native,restored,LinearStageRelease,load_one,WEIGHTS,device,acquire,unpack,UNIT,predict_cached,digest,LOCAL

def derivatives(grid):
    return [float(np.max(np.abs(np.diff(grid,axis=ax)))) for ax in (0,1)]
def geometry(x,z):
    assert x.ndim==2 and x.shape==z.shape and np.isfinite(x).all() and np.isfinite(z).all()
    stream_axis=int(np.argmax(derivatives(x)));vertical_axis=int(np.argmax(derivatives(z)))
    if stream_axis==vertical_axis:raise ValueError('Unknown PIV coordinate orientation')
    xp=x if stream_axis==1 else x.T;zp=z if stream_axis==1 else z.T
    xvec=xp.mean(0);zvec=zp.mean(1)
    assert np.allclose(xp,xvec[None,:],rtol=2e-4,atol=2e-6)
    assert np.allclose(zp,zvec[:,None],rtol=2e-4,atol=2e-6)
    def weights(q,n):
        if np.all(np.diff(q)<0):flip=True;q=q[::-1]
        elif np.all(np.diff(q)>0):flip=False
        else:raise ValueError('Non-monotone measurement grid')
        edge=np.r_[q[0]-.5*(q[1]-q[0]),(q[:-1]+q[1:])/2,q[-1]+.5*(q[-1]-q[-2])]
        target=np.linspace(edge[0],edge[-1],n+1)
        overlap=np.maximum(0,np.minimum(target[1:,None],edge[None,1:])-np.maximum(target[:-1,None],edge[None,:-1]))
        w=overlap/np.diff(target)[:,None]
        assert np.allclose(w.sum(1),1)
        return w,flip
    wx,fx=weights(xvec,64);wy,fy=weights(zvec,32)
    return wy,wx,fy,fx,stream_axis
def bind_seoul():
    locks={ph:verified(ph) for ph in ('confirmation','replication')}
    hashes={p:file_hash(ROOT/p) for p in ('seoul_source.json','seoul_reservation.json','seoul_transfer.py','seoul_issue.py')}
    unique_write(ROOT/'seoul_freeze.json',dict(registered_roles=locks,processing=hashes))
def verify_seoul():
    spec=json.loads((ROOT/'seoul_freeze.json').read_text())
    for ph,v in spec['registered_roles'].items():assert verified(ph)==v
    assert set(spec['registered_roles'])=={'confirmation','replication'}
    for p,h in spec['processing'].items():assert file_hash(ROOT/p)==h
    return file_hash(ROOT/'seoul_freeze.json')
def read():
    verify_seoul()
    from seoul_transfer import open_after_freeze
    mat=open_after_freeze()
    keys=['x','y']+[f'{c}_{s}' for s in ('filtered','smoothed','original') for c in ('u','v')]
    data=loadmat(mat,variable_names=keys,struct_as_record=False)
    cells=lambda var:np.asarray(data[var],dtype=object).ravel(order='F')
    kv={k:cells(k) for k in keys if k in data}
    select=None
    for method in ('filtered','smoothed','original'):
        us='u_'+method;vs='v_'+method
        if us in kv and vs in kv and kv[us][0].size and kv[vs][0].size:
            select=method;break
    if select is None:raise ValueError('No published u/v velocity field on initial observed frame')
    xs,zs,us,vs=(kv[k] for k in ('x','y','u_'+select,'v_'+select))
    assert len(xs)>=1440 and len(zs)>=1440 and len(us)>=1440 and len(vs)>=1440
    plan=json.loads((ROOT/'seoul_reservation.json').read_text());geom=geometry(xs[0],zs[0]);wy,wx,fy,fx,axis=geom
    cache=[];cover=[];info=[]
    for start in plan['origins']:
        win=[]
        for t in range(start,start+40):
            u,v=us[t],vs[t]
            assert u.ndim==2 and u.shape==v.shape==xs[0].shape,(t,u.shape)
            if xs[t].size:assert np.allclose(xs[t],xs[0]) and np.allclose(zs[t],zs[0])
            if axis!=1:u=u.T;v=v.T
            if fy:u=u[::-1,:];v=v[::-1,:]
            if fx:u=u[:,::-1];v=v[:,::-1]
            ok=np.isfinite(u)&np.isfinite(v)
            den=wy@ok.astype(np.float64)@wx.T
            cover.append(float(den.min()))
            if not (den>0).all():raise ValueError('Unmeasured output cells in fixed endpoint, raw frame '+str(t))
            win.append(np.stack([wy@np.where(ok,a,0)@wx.T/den for a in (u,v)]))
            info.append(dict(t=t,fraction_native=float(ok.mean()),min_output_coverage=float(den.min())))
        cache.append(np.stack(win,axis=1))
    fields=torch.tensor(np.stack(cache),dtype=torch.float32)
    audit=dict(file_sha=file_hash(mat),method=select,raw_grid=list(xs[0].shape),streamwise_array_axis=axis,flip_streamwise=fx,flip_vertical=fy,coverage_min=min(cover),observed_units='m/s',records=info)
    unique_write(LOCAL/'seoul'/'decoded_layout.json',audit)
    return fields,plan
@torch.inference_mode()
def seoul_iteration():
    lock=verify_seoul();dst=LOCAL/'seoul'/'issued.pt';met=dst.with_suffix('.json');plan=json.loads((ROOT/'seoul_reservation.json').read_text())
    if dst.is_file() and met.is_file():
        d=json.loads(met.read_text());assert d['freeze']==lock and d['cache_sha']==file_hash(dst)
        raw=torch.load(dst,map_location='cpu')
    else:
        uv,_=read();x=uv[:,:,:20].contiguous();y=uv[:,:,20:].contiguous();device()
        native=Native();net=restored('direct_long',42);lin=LinearStageRelease();simple=load_one('simple',42);norm=torch.load(WEIGHTS/'normalization.pt',map_location='cuda')
        allout=[]
        for x0 in x.split(2):
            z=x0.cuda();b,f,l,n=acquire(native,z,lin);assert n==4*len(z)
            v=b+UNIT*unpack(net((f-norm['mean'])/norm['scale'])[0]);allout.append([b.cpu(),v.cpu(),l.cpu(),predict_cached(simple,native,z,b).cpu()])
        raw=dict(x=x,y=y,**{tag:torch.cat(tensors) for tag,tensors in zip(('b','v','linear','simple'),zip(*allout))})
        tmp=dst.with_suffix('.part');torch.save(raw,tmp);tmp.replace(dst)
        rec=dict(freeze=lock,cache_sha=file_hash(dst),x=digest(x),y=digest(y),native_calls=len(x),denoises=4*len(x),layout=file_hash(LOCAL/'seoul'/'decoded_layout.json'));unique_write(met,rec);unique_write(ROOT/'seoul_cache.json',rec)
    rows=[dict(phase='third_facility',domain='real_seoul_cylinder',modality='real',geometry='cylinder',file='cylinder_wake_velocity_case_D2Q1.mat',group='Re563',origin=o,dt=1/15,rate=1) for o in plan['origins']]
    return {k:v for k,v in raw.items() if k!='y'},raw['y'],rows
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('operation',choices=['bind','issue']);a=p.parse_args()
    if a.operation=='bind':bind_seoul()
    else:
        x,y,rows=seoul_iteration();print(rows[0],x['x'].shape,y.shape)
