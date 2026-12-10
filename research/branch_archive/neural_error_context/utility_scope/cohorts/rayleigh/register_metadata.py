"""Inspect attributes and coordinate vectors only; never slice the velocity dataset here."""
import hashlib,json,os
from pathlib import Path
from collections import defaultdict
import h5py,numpy as np
ROOT=Path(__file__).resolve().parent
ARCH=Path(os.environ.get('DIPRED_WELL_RBC','/cpfs01/projects-HDD/cfff-3469a2cbe57f_HDD/public/PDE-all-benchmark/TheWell/rayleigh_benard'))
def sha(b):return hashlib.sha256(b).hexdigest()
def main():
    rank=lambda x:sha(('dipred/utility-independent-rbc/01/'+str(x)).encode())
    files=sorted((ARCH/'data/test').glob('*.hdf5'));sets=defaultdict(list)
    for path in files:
        with h5py.File(path) as h:
            rayleigh=float(h.attrs['Rayleigh']);prandtl=float(h.attrs['Prandtl'])
            shape=list(h['t1_fields/velocity'].shape)
            assert list(h['dimensions'].attrs['spatial_dims'])==['x','y'] and shape[1:]==[200,512,128,2]
            x,y,t=[h['dimensions/'+n][...] for n in ('x','y','time')]
            assert np.all(np.diff(t)>0) and np.all(np.diff(x)>0) and np.all(np.diff(y)>0)
            assert np.allclose(x[[0,-1]],[0,4]) and np.allclose(y[[0,-1]],[0,1])
            assert np.allclose(np.diff(x),4/(512-1),atol=1e-6) and np.allclose(np.diff(y),1/(128-1),atol=1e-6)
            sets[rayleigh].append(dict(domain='numerical_rayleigh_benard',geometry='thermal_convection',modality='numerical',file=path.name,group='Ra'+str(int(rayleigh)),rayleigh=rayleigh,prandtl=prandtl,dims=shape,velocity_dataset='t1_fields/velocity',bytes=path.stat().st_size,x_sha=sha(x.tobytes()),y_sha=sha(y.tobytes()),time_sha=sha(t.tobytes()),time_first=float(t[0]),time_last=float(t[-1]),dt_min=float(np.diff(t).min()),dt_median=float(np.median(np.diff(t))),dt_max=float(np.diff(t).max()),times=t.tolist()))
    # Two forcing/diffusion strata per Ra and different member slots within each Ra.
    chosen=[];unused=[];labels=[]
    for j,ra in enumerate(sorted(sets)):
        candidates=sets[ra];assert len(candidates)==7
        low=sorted([r for r in candidates if r['prandtl']<1],key=lambda r:rank(r['file']))
        high=sorted([r for r in candidates if r['prandtl']>1],key=lambda r:rank(r['file']))
        selected=[low[0],high[0]]
        for k,r in enumerate(selected):
            member=(2*j+k)%r['dims'][0]
            r.update(member=member,origins=[0,160],primary_windows=2,source_id='The Well official test, original file + member',member_identity='Archive index; release does not give unambiguous filename-to-PRNG label',row_key=r['file']+'#'+str(member))
            chosen.append(r);labels.append(r['file'])
        unused.extend(r['file'] for r in candidates if r['file'] not in labels)
    assert len(files)==35 and len(chosen)==10 and len(unused)==25
    out=dict(stage='metadata_reservation_only',dataset='Rayleigh–Bénard convection / The Well',source='https://huggingface.co/datasets/polymathic-ai/rayleigh_benard',license='CC BY 4.0',publisher_readme_sha=sha((ARCH/'README.md').read_bytes()),schema_sha=sha((ARCH/'rayleigh_benard.yaml').read_bytes()),selection='All five Rayleigh levels; within each, one SHA-ranked Pr<1 and one SHA-ranked Pr>1. Distinct member slots within Rayleigh. Explicit 200 timestamp vector per source. Only one selected member per file is eligible.',preprocessing='Stored X,Y grid axes, physical first and second velocity channels. Transpose T,X,Y,C to T,C,Y,X. Equal-area 4 vertical by 8 horizontal cells average to 32x64, preserving velocities in native nondimensional units. Consecutive release indices, original irregular times; no interpolation or time remapping, input-only or target gain fitting prohibited. Buoyancy, pressure, temperatures, and future auxiliary channels excluded.',records=chosen,unassigned_original_files=unused,scope='Ten initial-condition trajectories from ten distinct parameter files at the same published simulation system. Each early and late window of one file is nested in that file. Partial reuse of PRNG seeds across parameter files is possible. Deduplicate complete projected trajectories after separate full candidate lock. Freeze utility candidates and scoring before reading any speed value, last 25 test files and remaining members unopened.')
    s=json.dumps(out,indent=2)+'\n';p=ROOT/'reservation.json'
    if p.exists() and p.read_text()!=s:raise ValueError('reservation drift')
    p.write_text(s);print(sha(s.encode()),len(chosen),len(unused));print([(r['rayleigh'],r['prandtl'],r['member'],round(r['dt_min'],6),round(r['dt_max'],6)) for r in chosen])
if __name__=='__main__':main()
