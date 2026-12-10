"""Load registered physical fields after prospective binding; adapters also work on isolated cache roots."""
import concurrent.futures
import hashlib
import io
import json
import os
import struct
import zlib
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.io import loadmat
from mesh_geometry import TMP,fields,unpack_static,projector
from range_zip import bounded,coordinate,data_start

HERE=Path(__file__).resolve().parent
RAW=Path(os.environ.get('DIPRED_UTILITY_SCOPE_CACHE','/tmp/dipred-utility-scope-cohorts'))/'ntnu_source'

def strict_mat(url,size,meta,name):
    part=coordinate(url,size,meta);m=loadmat(io.BytesIO(part));return np.asarray(m[name]).ravel()

def weights(coords,low,high,count):
    assert np.all(np.diff(coords)>0)
    bounds=np.r_[coords[0]-(coords[1]-coords[0])/2,(coords[1:]+coords[:-1])/2,coords[-1]+(coords[-1]-coords[-2])/2];dest=np.linspace(low,high,count+1)
    w=np.maximum(0,np.minimum(bounds[1:][None,:],dest[1:,None])-np.maximum(bounds[:-1][None,:],dest[:-1,None]))/np.diff(dest)[:,None];assert np.allclose(w.sum(1),1);return w

def read_member_verified(url,size,r,outdir):
    outdir.mkdir(parents=True,exist_ok=True);name=r['name'].replace('\\','/').split('/')[-1];assert name in ('U.mat','V.mat')
    dest=outdir/name
    def correct():
        if not dest.is_file() or dest.stat().st_size!=r['size']:return False
        crc=0
        with dest.open('rb') as f:
            for slab in iter(lambda:f.read(4<<20),b''):crc=zlib.crc32(slab,crc)
        return crc==r['crc32']
    if correct():return dest
    start=data_start(url,size,r);chunk=4<<20;total=r['compressed'];indexes=list(range(0,total,chunk));parts=outdir/(name+'.parts');parts.mkdir(exist_ok=True)
    def fetch(off):
        p=parts/str(off);s=min(chunk,total-off)
        if not p.is_file() or p.stat().st_size!=s:
            b=bounded(url,start+off,s,size);tmp=p.with_suffix('.partial');tmp.write_bytes(b);tmp.replace(p)
    with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(fetch,indexes))
    tmp=dest.with_suffix('.partial');crc=0;decode=zlib.decompressobj(-15) if r['method']==8 else None
    with tmp.open('wb') as f:
        for off in indexes:
            b=(parts/str(off)).read_bytes();a=decode.decompress(b) if decode else b;f.write(a);crc=zlib.crc32(a,crc)
        if decode:
            tail=decode.flush();f.write(tail);crc=zlib.crc32(tail,crc);assert decode.eof
    assert tmp.stat().st_size==r['size'] and crc==r['crc32'];tmp.replace(dest)
    for off in indexes:(parts/str(off)).unlink()
    parts.rmdir();return dest

def ntnu(r):
    from new_panel import verified
    verified('ntnu')
    url='https://dataverse.no/api/access/datafile/'+str(r['file_id']);size=r['file_bytes'];m=r['members'];dst=RAW/Path(r['file']).stem;roi=json.loads((HERE/'sampling_protocol.json').read_text())['ntnu']['roi']
    x=strict_mat(url,size,m['X'],'X');y=strict_mat(url,size,m['Y'],'Y');wx=weights(x,roi[0][0],roi[1][0],64);wy=weights(y,roi[0][1],roi[1][1],32)
    seq=[i for a in r['origins'] for i in range(a,a+40)];vals={}
    for name in 'UV':
        mat=read_member_verified(url,size,m[name],dst);data=loadmat(mat,variable_names=[name])[name];assert list(data.shape)==r['shape_y_x_t'];vals[name]=np.ascontiguousarray(data[:,:,seq]);del data
    outputs=[];meta=[]
    for i,o in enumerate(r['origins']):
        samples=[];cov=[]
        for j in range(40):
            u,v=vals['U'][:,:,i*40+j],vals['V'][:,:,i*40+j];ok=np.isfinite(u)&np.isfinite(v);den=wy@ok.astype('float64')@wx.T;cov.append(float(den.min()))
            if np.min(den)>=.5:
                uv=np.stack([wy@np.where(ok,a,0)@wx.T/den for a in (u,v)]);samples.append(uv)
        meta.append(dict(origin=o,minimum_measured_area=min(cov),keep=len(samples)==40))
        if len(samples)==40:outputs.append(np.stack(samples,axis=1).astype('float32'))
    return outputs,meta

def mesh(r):
    from new_panel import verified
    verified('meshgraphnets')
    spec=json.loads((HERE/'mesh_reservation.json').read_text());geo=json.loads((HERE/'mesh_geometry.json').read_text());g=next(a for a in geo['all_static_records'] if a['record']==r['record']);obj=spec['object_identity'];n=r['payload_bytes'];url=obj['mediaLink'];record=r['record'];dst=TMP/f'issued_raw_{record:03d}.pb'
    if not dst.is_file():
        pieces=[bounded(url,r['payload_offset']+j,min(4<<20,n-j),int(obj['size'])) for j in range(0,n,4<<20)];p=dst.with_suffix('.partial');p.write_bytes(b''.join(pieces));p.replace(dst)
    data=dst.read_bytes();assert len(data)==n
    # Castagnoli checksum, as in the publisher's TFRecord trailer.
    table=[]
    for value in range(256):
        for _ in range(8):value=(value>>1)^(0x82f63b78 if value&1 else 0)
        table.append(value)
    c=0xffffffff
    for a in data:c=table[(c^a)&255]^(c>>8)
    c^=0xffffffff;assert (((c>>15)|(c<<17))+0xa282ead8)&0xffffffff==r['publisher_payload_crc32c_masked']
    outer=dict(fields(data));velocity=None;static={}
    for no,entry in fields(outer[1]):
        key=dict(fields(entry))[1].decode();assert no==1
        if key=='velocity':velocity=np.frombuffer(unpack_static(entry,key),dtype='<f4').reshape(600,-1,2)
        if key in ('mesh_pos','cells'):
            array=unpack_static(entry,key);assert hashlib.sha256(array).hexdigest()==g['coordinates_sha' if key=='mesh_pos' else 'cells_sha'];static[key]=np.frombuffer(array,dtype='<f4' if key=='mesh_pos' else '<i4').reshape(-1,2 if key=='mesh_pos' else 3)
    assert velocity is not None and velocity.shape[1]==g['nodes'];op=projector(static['mesh_pos'],static['cells'],geo['roi']);assert hashlib.sha256(op.data.tobytes()+op.indices.tobytes()+op.indptr.tobytes()).hexdigest()==g['projector_sha256_values']
    windows=[];meta=[]
    for o in r['origins']:
        v=velocity[o:o+40];assert np.isfinite(v).all();w=(op@v.transpose(1,0,2).reshape(op.shape[1],80)).reshape(32,64,40,2).transpose(3,2,0,1).astype('float32');windows.append(w);meta.append(dict(origin=o,minimum_measured_area=1.,keep=True))
    return windows,meta
