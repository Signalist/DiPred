"""Independently check protocol guards, shared-reference replay, result identities and complete files."""
import hashlib
import json
import platform
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from .data import Bases,HERE,OUT,ROLES,read_cases,rows_for,common_tape,OLD_RESULTS,tape_path
from .fit import load_weights,fit_operators,fit_readouts
from .model import ARMS,correct
from .stream import Forecast
from .delay import load as load_delay, prediction as delay_prediction
from .common_only import SharedForecast,apply as shared_prediction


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
    receipts=[]
    for role in ('fit',*ROLES):
        rows=rows_for(role)
        for proto in ('A','B'):
            path=tape_path(rows,proto)
            data=torch.load(path)
            assert tuple(data.shape)==(len(rows),9,2,2,20,32,64)
            receipts.append(dict(role=role,protocol=proto,id=path.stem,shape=list(data.shape),
                                 field_sha256=hashlib.sha256(memoryview(data.numpy())).hexdigest()))
    (OUT/'reference-inputs.json').write_text(json.dumps(receipts,indent=2)+'\n')
    base=Bases()
    train,source=read_cases('fit')
    for proto in ('A','B'):
        tape=common_tape(base,'fit',proto,train,source)
        original,heads=load_weights(proto)
        trained=fit_operators(train,tape,proto)
        refit=fit_readouts(train,tape,proto,trained)
        deviation=max([(original[k]-v).abs().max().item() for k,v in trained.items()]
                      +[(heads[k]-v).abs().max().item() for k,v in refit.items()])
        audit['ridge_refit_max_'+proto]=deviation
        assert deviation<1e-6
    uv,rows=read_cases('selection')
    uv0=uv[:1]
    x=uv[:5,:,:20].cuda()
    for proto in ('A','B'):
        stream=Forecast(x,proto,'physical',base)
        expected=common_tape(base,'selection',proto,uv,rows)[:5]
        ops,heads=load_weights(proto)
        net,dw=load_delay(proto,'physical')
        max_field=max_energy=reference_diff=max_mean_change=0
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
            alt=delay_prediction(net,'physical',dw,h,r,stream.native,stream.reference)
            local_mean=(alt.double()-stream.reference.double()).mean(2).abs().max().item()
            max_mean_change=max(max_mean_change,local_mean)
            if proto=='B':
                reference_diff=max(reference_diff,(stream.reference.cpu()-expected[:,j,1]).abs().max().item())
                stream.reveal(y)
                assert torch.equal(stream.r,y-stream.native)
        expect_error(stream.issue)
        assert max_energy<1e-12 and max_field<1e-7 and max_mean_change<1e-7
        if proto=='B':
            assert reference_diff<1e-4
        audit[proto]=dict(delay_mean_change=max_mean_change,max_field_difference=max_field,max_gain_identity_error=max_energy,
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
            for s,arm_count in [('long',6),('short',6),('delay',4),('cl',3),('ts',1),('base',3),('common',2)]:
                t=pd.read_csv(OUT/f'{s}-{role}-{proto}-blocks.csv.gz')
                assert t.arm.nunique()==arm_count and len(t)==18*arm_count*len(rows_for(role))
    # Cross-check the published algebra against the independent measured target energy.
    target_max=0.
    for role in ROLES:
        uv,rows=read_cases(role)
        saved=pd.read_csv(OUT/f'{role}-A-complement.csv.gz').set_index(['file','start','block']).sort_index()
        for i,row in enumerate(rows):
            y=uv[i,:,20:].cuda().double().unflatten(1,(9,20)).transpose(0,1)
            for op,dim in [('time',2),('dx',4),('dy',3)]:
                e=y.diff(dim=dim).square().flatten(1).mean(1).cpu().numpy()
                ref=saved.loc[(row['file'],row['start']),op+'_X'].sort_index().to_numpy()
                target_max=max(target_max,float(np.abs(e-ref).max()))
    assert target_max<1e-8
    audit['measured_target_derivative_max']=target_max
    for proto in ('A','B'):
        stream=SharedForecast(x[:1],proto,base=base)
        for j in range(2):
            h,r=stream.h,stream.r
            pub=stream.issue()
            probe=shared_prediction('shared',h,r,stream.native,stream.reference,stream.weight)
            assert torch.equal(probe,pub)
            if proto=='B':
                stream.reveal(uv0[:,:,20*j+20:20*j+40].cuda())
    extra=json.loads((OUT/'extra-identities.json').read_text())
    n=len(extra['cases'])
    names={r['file'] for r in extra['cases']}
    assert names=={r['file'] for r in json.loads((HERE/'extra-panel.json').read_text())['files']}-set(extra['overlapping_files'])
    extra_audit=[]
    for proto,k in [('A',8),('B',9)]:
        blk=pd.read_csv(OUT/f'extra-{proto}-blocks.csv.gz')
        fr=pd.read_csv(OUT/f'extra-{proto}-frames.csv.gz')
        keys=['file','arm','channel','block']
        m=fr.groupby(keys).mse.mean()
        b=blk.set_index(keys).mse
        assert len(fr)==n*180*2*k and len(blk)==n*9*2*k and set(blk.file)==names
        assert len(b)==len(m) and not b.index.duplicated().any()
        error=(m-b).abs().max()
        assert error<5e-10 and np.isfinite(fr.mse).all()
        extra_audit.append(dict(protocol=proto,files=n,frame_rows=len(fr),failed=int(blk.failed.sum()),frame_error=error))
    for proto in ('A','B'):
        b=pd.read_csv(OUT/f'extra-legacy-{proto}-blocks.csv.gz')
        f=pd.read_csv(OUT/f'extra-legacy-{proto}-frames.csv.gz')
        k=['file','arm','channel','block']
        diff=(f.groupby(k).mse.mean()-b.set_index(k).mse).abs().max()
        assert len(f)==n*180*2*7 and len(b)==n*9*2*7 and diff<5e-10
        extra_audit.append(dict(protocol=proto,coverage='secondary',files=n,frame_rows=len(f),
                                failed=int(b.failed.sum()),frame_error=diff))
    audit['extra']=extra_audit
    audit['reference_reproduction']=meta
    audit['environment']=dict(python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,
                              gpu=torch.cuda.get_device_name(),numpy=np.__version__,pandas=pd.__version__)
    (OUT/'verification.json').write_text(json.dumps(audit,indent=2)+'\n')
    names=sorted(p for p in OUT.iterdir() if p.is_file() and p.name!='SHA256SUMS')
    (OUT/'SHA256SUMS').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+p.name+'\n' for p in names))

if __name__=='__main__':
    main()
