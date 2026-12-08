"""Independently check protocol guards, shared-reference replay, result identities and complete files."""
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import Bases,HERE,OUT,ROLES,read_cases,rows_for,common_tape,OLD_RESULTS
from .fit import load_weights
from .model import ARMS,correct
from .stream import Forecast


def expect_error(call):
    try:
        call()
    except (RuntimeError,ValueError):
        return
    raise AssertionError('Out-of-order operation accepted')


@torch.no_grad()
def main():
    audit={}
    owners={}
    for role in ('fit',*ROLES):
        for r in rows_for(role):
            identity=r.get('full_velocity_sha',r['file'])
            assert owners.setdefault(identity,role)==role
    audit['unique_trajectories_per_role']={role:sum(v==role for v in owners.values()) for role in set(owners.values())}
    base=Bases()
    uv,rows=read_cases('selection')
    x=uv[:5,:,:20].cuda()
    for proto in ('A','B'):
        stream=Forecast(x,proto,'physical',base)
        expected=common_tape(base,'selection',proto,uv,rows)[:5]
        ops,heads=load_weights(proto)
        max_field=max_energy=reference_diff=0
        expect_error(lambda:stream.reveal(x))
        for j in range(9):
            h,r=stream.h,stream.r
            out=stream.issue()
            assert torch.isfinite(out).all()
            if proto=='A':
                expect_error(lambda:stream.reveal(x))
                assert torch.equal(stream.h,out)
            else:
                expect_error(stream.issue)
                expect_error(lambda:stream.reveal(x[:,:,:-1]))
            y=uv[:5,:,20*j+20:20*j+40].cuda()
            # Independent float64 check of the issue-time improvement relative to its anchor.
            e=(y.double()-stream.reference.double())
            d=(out.double()-stream.reference.double())
            diff=(e.square()-(y.double()-out.double()).square()).mean()
            defect=(diff-(2*e*d-d.square()).mean()).abs().item()
            max_energy=max(max_energy,defect)
            replay=correct('physical',h,r,stream.native,stream.reference,ops,heads['strong','physical'])
            max_field=max(max_field,(out-replay).abs().max().item())
            if proto=='B':
                reference_diff=max(reference_diff,(stream.reference.cpu()-expected[:,j,1]).abs().max().item())
                stream.reveal(y)
                assert torch.equal(stream.r,y-stream.native)
        expect_error(stream.issue)
        assert max_energy<1e-12 and max_field<1e-7
        if proto=='B':
            assert reference_diff<1e-4
        audit[proto]=dict(max_field_difference=max_field,max_gain_identity_error=max_energy,
                          live_vs_B_reference_tape_max=reference_diff if proto=='B' else None)
    meta=[]
    for role in ROLES:
        for proto,method in [('A','affine_mask'),('B','stack')]:
            d=pd.read_csv(OUT/f'long-{role}-{proto}-blocks.csv.gz')
            keys=['file','start','block','channel']
            cur=d[d.arm=='reference'].set_index(keys).mse
            old=pd.read_csv(OLD_RESULTS/role/f'{proto}-{method}-blocks.csv.gz').set_index(keys).mse
            meta.append(dict(role=role,protocol=proto,absolute_block_channel_max=(cur-old).abs().max(),
                             aggregate_relative_percent=100*(cur.mean()/old.mean()-1)))
            f=pd.read_csv(OUT/f'fork-{role}-{proto}.csv.gz')
            assert f.groupby(['file','start']).root.nunique().eq(1).all()
            c=pd.read_csv(OUT/f'{role}-{proto}-complement.csv.gz')
            assert c.filter(regex='_closure$').abs().max().max()<1e-12
            for s,arm_count in [('long',6),('short',6),('delay',4),('cl',3),('ts',1),('base',3)]:
                t=pd.read_csv(OUT/f'{s}-{role}-{proto}-blocks.csv.gz')
                assert t.arm.nunique()==arm_count and len(t)==18*arm_count*len(rows_for(role))
    audit['reference_reproduction']=meta
    audit['environment']=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                              gpu=torch.cuda.get_device_name(),numpy=np.__version__,pandas=pd.__version__)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    names=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS')
    (OUT/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in names))

if __name__=='__main__':
    main()
