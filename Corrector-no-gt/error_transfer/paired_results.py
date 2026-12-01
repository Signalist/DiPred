"""Paired record/condition summaries for frozen methods without treating windows or seeds as replications."""
import argparse
import itertools
import json
import numpy as np
import pandas as pd
from .data import ROOT

SPANS=((1,20),(1,200),(161,200),(1,400),(361,400),(1,800),(761,800),(1,840),(801,840),(1,960),(921,960),(1,1200),(1161,1200))
COLS=['mse','dc','pred_ac','truth_ac','cross_ac','plane_radius','plane_angle','outside_plane','jump_mse','high_k_mse']


def summarize(d,role,H,layout,seed,b,cb,main):
    base=ROOT/'results/matched'
    paths=sorted(base.glob(f'{d}_{role}_{H}_{layout}_b{b}_c{cb}_s{seed}_*.csv.gz'))
    if not paths:raise ValueError('no requested matched run')
    parts=[];frames=[];audit=[];files=[]
    for path in paths:
        df=pd.read_csv(path);arm=df.arm.iloc[0]
        frame_cols=[f'e{i+1}' for i in range(20)]
        if df.duplicated(['file','origin','t']).any() or df.isna()[frame_cols+['mse']].any().any():
            raise ValueError((path,'incomplete'))
        groups=df.groupby(['condition','file','origin'])
        if not (groups.t.size()==H//20).all() or not (groups.t.nunique()==H//20).all():raise ValueError(path)
        vals=df[frame_cols].to_numpy();dv=abs(vals.mean(1)-df.mse.to_numpy()).max()
        if not np.isfinite(vals).all() or dv>1e-6:raise ValueError((path,dv))
        comp=abs(df.mse-(df.dc+df.pred_ac+df.truth_ac-2*df.cross_ac)).max()
        stats=dict(arm=arm,files=df.file.nunique(),conditions=df.condition.nunique(),origins=groups.ngroups,
                   windows=len(df),max_frame_to_window_delta=dv,max_dc_identity_error=comp,
                   finite_frames=np.isfinite(vals).sum().item(),max_frame_mse=float(vals.max()))
        if 'outside_plane' in df:
            stats['max_plane_identity_error']=abs(df.mse-df.plane_radius-df.plane_angle-df.outside_plane).max()
        audit.append(stats)
        # Reduce first to complete records, then independently to whole physical Reynolds groups.
        frame=df.groupby(['condition','file','t'])[frame_cols].mean().groupby(level=['condition','t']).mean().groupby(level='t').mean()
        frames.extend(dict(arm=arm,lead=int(t)+1+i,mse=v) for t,row in frame.iterrows() for i,v in enumerate(row))
        for lo,hi in SPANS:
            if hi>H or (hi in (840,960) and H!=hi):continue
            a=df[(df.t>=lo-1)&(df.t<hi)]
            columns=[k for k in COLS if k in a]
            file=a.groupby(['condition','file','origin'])[columns].mean().groupby(level=['condition','file']).mean().reset_index()
            file['arm']=arm;file['lo']=lo;file['hi']=hi;files.append(file)
            cond=file.groupby('condition')[columns].mean().reset_index()
            cond['arm']=arm;cond['lo']=lo;cond['hi']=hi;parts.append(cond)
    results=pd.concat(parts,ignore_index=True)
    all_files=pd.concat(files,ignore_index=True)
    paired=[]
    for (lo,hi),grp in results.groupby(['lo','hi']):
        pivot=grp.pivot(index='condition',columns='arm',values='mse').sort_index()
        if main not in pivot:raise ValueError(('missing primary',main))
        fp=all_files[(all_files.lo==lo)&(all_files.hi==hi)].pivot(index=['condition','file'],columns='arm',values='mse')
        if pivot.isna().any().any() or fp.isna().any().any():raise ValueError((lo,hi,'unpaired'))
        a=pivot[main].to_numpy()
        if len(a)<=6:
            picks=np.array(list(itertools.product(range(len(a)),repeat=len(a))))
        else:
            picks=np.random.default_rng(46021).integers(len(a),size=(20000,len(a)))
        for arm in pivot:
            other=pivot[arm].to_numpy()
            gains=100*(1-a[picks].mean(1)/other[picks].mean(1))
            paired.append(dict(primary=main,other=arm,lo=lo,hi=hi,primary_mse=a.mean(),other_mse=other.mean(),
                               reduction_pct=100*(1-a.mean()/other.mean()),lo95=np.quantile(gains,.025),
                               hi95=np.quantile(gains,.975),condition_wins=int((a<other).sum()),conditions=len(a),
                               record_wins=int((fp[main]<fp[arm]).sum()),records=len(fp)))
    folder=ROOT/'results/summary';folder.mkdir(exist_ok=True)
    tag=f'{d}_{role}_{H}_{layout}_b{b}_c{cb}_s{seed}'
    for prefix,obj in [('paired',pd.DataFrame(paired)),('conditions',results),('files',all_files),
                       ('frames',pd.DataFrame(frames)),('audit',pd.DataFrame(audit))]:
        obj.to_csv(folder/f'{tag}_{prefix}.csv.gz',index=False)
    return pd.DataFrame(paired)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('domain');p.add_argument('--role',default='test');p.add_argument('--horizon',type=int,default=1200)
    p.add_argument('--layout',default='grid');p.add_argument('--backbone',type=int,default=42);p.add_argument('--calibration-backbone',type=int,default=42)
    p.add_argument('--seed',type=int,default=42);p.add_argument('--main',required=True)
    a=p.parse_args();res=summarize(a.domain,a.role,a.horizon,a.layout,a.seed,a.backbone,a.calibration_backbone,a.main)
    print(res.query('lo==1 and hi==200')[['other','reduction_pct','lo95','hi95','condition_wins','record_wins']].to_string(index=False))
