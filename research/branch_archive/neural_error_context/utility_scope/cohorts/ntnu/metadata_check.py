"""Validate both adapters and their physical grids before any dynamic field is opened."""
import hashlib,json
from pathlib import Path
import numpy as np
from scipy import sparse
from new_panel import HERE,iteration,row_meta
from velocity_sources import weights,TMP

def main():
    out={}
    for role in ('ntnu','meshgraphnets'):
        p=HERE/(role+'_binding.json')
        if p.is_file():out[role]='Already bound; metadata-only check skipped the iterator.'
        else:
            try:next(iteration(role));raise ValueError('Expected binding guard')
            except FileNotFoundError as e:assert e.filename==str(p);out[role]='Missing prospective binding stopped iterator before any dynamic request.'
    ntnu=json.loads((HERE/'reservation.json').read_text())['records'];geom=json.loads((HERE/'mesh_geometry.json').read_text());plan=json.loads((HERE/'sampling_protocol.json').read_text())
    roi=plan['ntnu']['roi'];minimum=1.
    for r in ntnu:
        ny,nx,nt=r['shape_y_x_t'];assert nx==ny==160 and nt==750
        wy=weights(np.linspace(*r['y_bounds'],ny),roi[0][1],roi[1][1],32);wx=weights(np.linspace(*r['x_bounds'],nx),roi[0][0],roi[1][0],64)
        coverage=wy@np.ones((ny,nx))@wx.T;assert np.allclose(coverage,1);minimum=min(minimum,float(coverage.min()))
        for o in r['origins']:
            x=row_meta('ntnu',r,o);assert abs(x['raw_last']-x['raw_first']-39/15)<1e-5
    for g in geom['all_static_records']:
        d=sparse.load_npz(TMP/f"operator_{g['record']:03d}.npz");assert d.shape==(2048,g['nodes']) and np.allclose(d.sum(1),1);assert hashlib.sha256(d.data.tobytes()+d.indices.tobytes()+d.indptr.tobytes()).hexdigest()==g['projector_sha256_values']
    print(json.dumps(dict(guard=out,ntnu_trajectory_count=len(ntnu),ntnu_regime_count=len(set(r['condition'] for r in ntnu)),minimum_geometric_coverage=minimum,mesh_full_fluid_projection_count=len(geom['all_static_records']),mesh_roi=geom['roi'],dynamic_arrays_read=0),indent=2))
if __name__=='__main__':main()
