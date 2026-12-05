"""Lock selected official test groups from public coordinate metadata; never request a field slice."""
import hashlib,json,os
from collections import defaultdict
from pathlib import Path
import h5py
import numpy as np
from reserve_panel import ROOT,H
WELL=Path(os.environ.get('DIPRED_WELL_SHEAR','/cpfs01/projects-HDD/cfff-3469a2cbe57f_HDD/public/PDE-all-benchmark/TheWell/shear_flow'))
def run():
    paths=sorted((WELL/'data/test').glob('*.hdf5'));bins=defaultdict(list)
    for p in paths:
        with h5py.File(p) as f:
            a=f['t1_fields/velocity']
            dims=list(a.shape)
            axes=[x.decode() if isinstance(x,bytes) else str(x) for x in f['dimensions'].attrs['spatial_dims']]
            assert dims==[4,200,256,512,2] and axes==['x','y']
            x,y,t=[f['dimensions/'+k][...] for k in ('x','y','time')]
            assert all(np.all(np.diff(z)>0) for z in (x,y,t))
            assert np.allclose(np.diff(t),.1,rtol=0,atol=1e-11)
            re=int(f.attrs['Reynolds']);sc=float(f.attrs['Schmidt'])
            bins[re].append(dict(file=p.name,group=str(re),Re=re,Sc=sc,shard_size=p.stat().st_size,raw_dims=dims,axes=axes,coord_bounds=[[float(v[0]),float(v[-1])] for v in (x,y)],coord_sha={k:H(v.tobytes()) for k,v in zip(('x','y','time'),(x,y,t))},field_path='t1_fields/velocity',dt=float(t[1]-t[0])))
    rank=lambda s:H(('dipred-utility/shear/v1/'+s).encode())
    groups=sorted(bins,key=lambda re:rank(str(re)))
    panels={k:[] for k in ('confirmation','replication','unassigned')}
    for i,re in enumerate(groups):
        role=('confirmation','replication')[i%2]
        cases=sorted(bins[re],key=lambda r:rank(r['file']))
        members=sorted(range(4),key=lambda j:rank(str(re)+'/'+str(j)))
        for j,r in enumerate(cases):
            if j<3:
                r.update(domain='numerical_periodic_shear',modality='numerical',geometry='periodic_shear',member=members[j],origins=[0,160],key='well/shear_flow/test/'+r['file'])
                panels[role].append(r)
            else:
                panels['unassigned'].append(r['file'])
    assert len(paths)==28 and all(len(panels[r])==6 for r in ('confirmation','replication'))
    out=dict(panels=panels,readme_sha=H((WELL/'README.md').read_bytes()),schema_sha=H((WELL/'shear_flow.yaml').read_bytes()),usage='No speed field, tracer or target accessed. Four Re split between stages by predetermined hash. Three distinct files within each Re each contribute a different embedded member; do not equate Schmidt with an independent change of velocity physics. Six original files and 12 disjoint windows per stage; remaining 16 files are unassigned. Identical velocity checks after weights frozen.',physical='Native velocities in dataset/simulation units; no per-file gain fit, physical axis x is image width, y image height. Transpose [T,X=256,Y=512,C=2] to [T,C,Y,X], 16x4 nonoverlap areal means to 32 rows by 64 columns. Original checkpoint normalization stays unchanged. Times native dt 0.1 in simulation units; no mapping to RealPDE seconds.',source='https://huggingface.co/datasets/polymathic-ai/shear_flow',license='CC BY 4.0, The Well / Rudy Morel, Flatiron Institute; local official test data.',known_membership='Not identified in audited DiPred corrector/protocol registries; upstream opaque backbone training cannot be certified.')
    body=json.dumps(out,indent=2)+'\n';dst=ROOT/'well_reservation.json'
    if dst.exists() and dst.read_text()!=body:raise ValueError('shear holdout drift')
    dst.write_text(body);print(H(body.encode()),{key:len(val) for key,val in panels.items()},groups)
if __name__=='__main__':run()
