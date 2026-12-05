"""Reserve two distinct acquisitions per turbulence/wave condition using metadata only."""
import hashlib,io,json,re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scipy.io import loadmat
from range_zip import entries,coordinate
HERE=Path(__file__).resolve().parent

def read_record(spec):
    f,condition,target=spec;size=f['filesize'];url='https://dataverse.no/api/access/datafile/'+str(f['id']);names=entries(url,size)
    rootpaths={r['name'].replace('\\','/').rsplit('/',1)[0] for r in names if '/' in r['name'].replace('\\','/')}
    roots=[root for root in rootpaths if re.search(r'/A(?:050|100)_'+str(target)+r'$', '/'+root,re.I)];assert len(roots)==1,(roots,rootpaths)
    prefix=roots[0];picked={}
    for r in names:
        path=r['name'].replace('\\','/');folder,_,name=path.rpartition('/')
        if folder==prefix and name.lower() in ['x.mat','y.mat','t.mat','u.mat','v.mat']:picked[name.split('.')[0].upper()]=r
    assert set(picked)==set('XYTUV'),(prefix,picked,[(r['name']) for r in names[:24]])
    values={};coord_sha={}
    for k in 'XYT':
        buf=coordinate(url,size,picked[k]);m=loadmat(io.BytesIO(buf));a=m.get(k)
        if a is None:
            keys=[p for p in m if not p.startswith('__')];assert len(keys)==1,keys;a=m[keys[0]]
        a=a.ravel();assert np.isfinite(a).all();values[k]=a;coord_sha[k]=hashlib.sha256(buf).hexdigest()
    x,y,t=[values[k] for k in 'XYT'];assert all(np.all(np.diff(a)>0) or np.all(np.diff(a)<0) for a in (x,y))
    assert len(t)>=200 and np.all(np.diff(t)>0);dt=np.median(np.diff(t));assert abs(dt*15-1)<.01
    origins=[0,len(t)-40]
    return dict(file=f['filename'],file_id=f['id'],file_bytes=size,publisher_hash=f['checksum'],archive_id=f['persistentId'],condition=condition,replicate=target,root=prefix,members=picked,coordinates_sha=coord_sha,shape_y_x_t=[len(y),len(x),len(t)],x_bounds=[float(x[0]),float(x[-1])],y_bounds=[float(y[0]),float(y[-1])],x_spacing=[float(np.diff(x).min()),float(np.diff(x).max())],y_spacing=[float(np.diff(y).min()),float(np.diff(y).max())],t_min=float(t[0]),t_max=float(t[-1]),dt_min=float(np.diff(t).min()),dt_median=float(dt),dt_max=float(np.diff(t).max()),origins=origins,raw_window_times=[t[i:i+40].tolist() for i in origins],component_units='m/s',time_units='s',space_units='m',velocity_data_accessed=False)

def main():
    inv=json.loads((HERE/'publisher_inventory.json').read_text());byname={f['filename']:f for f in inv['files']};specs=[]
    for cond in ('3A_e011','3A_e018','3B_e011','3B_e018'):
        for split,member in [('I',1),('VI',31)]:
            f=byname[f'{cond}_{split}.zip'];assert not f['restricted'];specs.append((f,cond,member))
    with ThreadPoolExecutor(4) as pool: rows=list(pool.map(read_record,specs))
    p=HERE/'reservation.json';data=dict(source='doi:10.18710/ZZPUNJ',cohort='NTNU water channel experiment 3',publisher_version=inv['version'],records=rows,selection='Four predeclared measured wave regimes (two turbulent inflows x two wave amplitudes); run 1 from part I and run 31 from part VI in each. Two predeclared nonoverlapping early/late windows per acquisition. No-wave backdrops reserved. Eight archives, four physical regimes; visits to one water channel. Wave-probe and derived data excluded.',unissued=True)
    src=json.dumps(data,indent=2)+'\n'
    if p.is_file() and p.read_text()!=src:raise ValueError('Reservation changed')
    p.write_text(src);print(hashlib.sha256(src.encode()).hexdigest());
    for r in rows:print(r['file'],r['replicate'],r['shape_y_x_t'],r['x_bounds'],r['y_bounds'],r['dt_min'],r['dt_median'],r['dt_max'],sum(r['members'][k]['compressed'] for k in 'UV'),flush=True)
if __name__=='__main__':main()
