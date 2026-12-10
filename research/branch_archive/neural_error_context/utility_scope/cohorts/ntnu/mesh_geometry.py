"""Read only the static protobuf map values, then construct a common downstream physical ROI."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,struct,time
from pathlib import Path
import numpy as np
import requests
from scipy import sparse
from matplotlib.tri import Triangulation
from range_zip import bounded
HERE=Path(__file__).resolve().parent;TMP=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))/'meshgraphnets';TMP.mkdir(parents=True,exist_ok=True)

def readvar(b,p):
    v=0;s=0
    while True:
        a=b[p];p+=1;v|=(a&127)<<s
        if a<128:return v,p
        s+=7

def item(b,p):
    tag,p=readvar(b,p);assert tag%8==2;length,p=readvar(b,p);return tag//8,p,p+length

def fields(b):
    p=0
    while p<len(b):
        n,i,j=item(b,p);assert j<=len(b);yield n,b[i:j];p=j
    assert p==len(b)

def unpack_static(data,key):
    e=dict(fields(data));assert e[1].decode()==key
    kind,seq=next(fields(e[2]));assert kind==1
    values=[v for k,v in fields(seq) if k==1];return b''.join(values)

def static_record(spec,rec):
    obj=spec['object_identity'];url=obj['mediaLink'];size=int(obj['size']);start=rec['payload_offset'];end=start+rec['payload_bytes'];case=rec['record'];d=TMP/f'meta_{case:03d}.npz';ids={}
    if not d.exists():
        hdr=bounded(url,start,5,size);tag=hdr[0];n,ph=readvar(hdr,1);assert tag==10 and start+ph+n==end
        p=start+ph;values={};seen=[]
        while p<end:
            # Every original key has >=5 bytes. Nine bytes stop before the start of its map value.
            head=bounded(url,p,9,size);n,ent,endrel=item(head,0);assert n==1;kt,ki,kend=item(head,ent);assert kt==1
            assert ki<=9 and kend-ki>=5
            key=(head[ki:kend] if kend<=9 else head[ki:]+bounded(url,p+9,kend-9,size)).decode();seen.append(key)
            if key in ('cells','mesh_pos','node_type'):
                buf=bounded(url,p+ent,endrel-ent,size);data=unpack_static(buf,key);desc=spec['feature_schema']['features'][key];values[key]=np.frombuffer(data,dtype=desc['dtype']).reshape(desc['shape'])[0]
            elif key not in ('velocity','pressure'):raise ValueError(key)
            p+=endrel
        assert p==end and set(seen)==set(spec['feature_schema']['field_names']);np.savez(d,**values)
    else:values=dict(np.load(d))
    v=values['mesh_pos'];tris=values['cells'];edges=np.sort(np.concatenate([tris[:,[0,1]],tris[:,[1,2]],tris[:,[2,0]]]),1);edges,counts=np.unique(edges,axis=0,return_counts=True);bd=np.unique(edges[counts==1]);bounds=[v.min(0),v.max(0)];inner=bd[((v[bd]-bounds[0]>1e-5)&(bounds[1]-v[bd]>1e-5)).all(axis=1)];assert len(inner)>=6
    phys=dict(record=case,nodes=len(v),triangles=len(tris),box=np.stack(bounds).tolist(),obstacle_box=np.stack([v[inner].min(0),v[inner].max(0)]).tolist(),inner_boundary_nodes=len(inner),coordinates_sha=hashlib.sha256(v.tobytes()).hexdigest(),cells_sha=hashlib.sha256(tris.tobytes()).hexdigest(),node_types_sha=hashlib.sha256(values['node_type'].tobytes()).hexdigest());print('geometry',case,phys['obstacle_box'],flush=True);return phys

def projector(coords,cells,roi):
    (x0,y0),(x1,y1)=roi;h,w=32,64;s=4
    xv=x0+(np.arange(w*s)+.5)*(x1-x0)/(w*s);yv=y0+(np.arange(h*s)+.5)*(y1-y0)/(h*s);xx,yy=np.meshgrid(xv,yv);pts=np.stack([xx.ravel(),yy.ravel()],1)
    tri=Triangulation(coords[:,0],coords[:,1],cells);ids=tri.get_trifinder()(pts[:,0],pts[:,1]);assert (ids>=0).all()
    nodes=cells[ids];vv=coords[nodes].astype('float64');basis=np.stack([vv[:,1]-vv[:,0],vv[:,2]-vv[:,0]],axis=2);ab=np.linalg.solve(basis,(pts-vv[:,0])[:,:,None])[:,:,0];bary=np.column_stack([1-ab.sum(1),ab]);assert bary.min()>-1e-5
    rows=np.arange(h*w).reshape(h,w).repeat(s,0).repeat(s,1).ravel();op=sparse.csr_matrix(((bary/(s*s)).ravel(),(np.repeat(rows,3),nodes.ravel())),shape=(h*w,len(coords)))
    expected=pts.reshape(h,s,w,s,2).mean((1,3)).reshape(h*w,2);assert np.allclose(op@coords,expected,atol=1e-7) and np.allclose(op.sum(1),1)
    return op

def main():
    spec=json.loads((HERE/'mesh_reservation.json').read_text());rows=spec['selected']
    with ThreadPoolExecutor(4) as pool:geo=list(pool.map(lambda r:static_record(spec,r),rows))
    low=[max(g['obstacle_box'][1][0] for g in geo), max(g['box'][0][1] for g in geo)];high=np.min([g['box'][1] for g in geo],0).tolist();assert low[0]<high[0] and low[1]<high[1];roi=[low,high]
    for g in geo:
        a=np.load(TMP/f"meta_{g['record']:03d}.npz");op=projector(a['mesh_pos'],a['cells'],roi);p=TMP/f"operator_{g['record']:03d}.npz";sparse.save_npz(p,op);g['projector_sha256_values']=hashlib.sha256(op.data.tobytes()+op.indices.tobytes()+op.indptr.tobytes()).hexdigest()
    out=dict(all_static_records=geo,roi=roi,space='x-right and y-up in native COMSOL mesh coordinates. Left edge is largest downstream obstacle x across selected records. Other edges are the intersection of domain boundaries. All-fluid common rectangle, regular 32 y x 64 x; 4x4 midpoint quadrature of piecewise-linear finite-element field, every point lies within released triangles.',mesh_metadata_only=True,velocity_or_pressure_bytes_requested=0)
    (HERE/'mesh_geometry.json').write_text(json.dumps(out,indent=2)+'\n');print('fixed ROI',roi,flush=True)
if __name__=='__main__':main()
