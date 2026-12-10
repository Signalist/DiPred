"""Supplementary cluster sensitivity, preserving the primary physical-file estimate."""
import pandas as pd
from seven_bank import HERE
MET=['mse','mean_field','dynamic','lag1','lag4']
def run():
    pairs=pd.read_csv(HERE/'well_field_distances.csv')
    records=[];for_comparison=[]
    for phase in ('confirmation','replication'):
        d=pd.read_csv(HERE/f'well_{phase}_review_cases.csv.gz')
        d['cluster']=d.file
        for lo in (1e-6,):
            near=pairs[(pairs.phase==phase)&(pairs.other_phase==phase)&(pairs.origin==pairs.other_origin)].groupby(['file','other_file']).agg(windows=('relative_rms','count'),max_rel=('relative_rms','max'))
            for (f,g),r in near.iterrows():
                if r.windows==2 and r.max_rel<lo:d.loc[d.file==f,'cluster']=g
        c=d.groupby(['group','cluster','arm'])[MET].mean().reset_index()
        file=d.groupby(['group','file','arm'])[MET].mean().reset_index()
        for name,z in [('physical_file',file.groupby('arm')[MET].mean()),('velocity_cluster',c.groupby('arm')[MET].mean()),('Re_then_velocity_cluster',c.groupby(['arm','group'])[MET].mean().groupby('arm').mean())]:
            rec=z.reset_index().assign(phase=phase,weighting=name,unique_fields=c.cluster.nunique());records.append(rec)
            for baseline in ('matched_affine_1200','history_42','increment_ar','empirical'):
                a,b=z.loc['field_42'],z.loc[baseline]
                for_comparison.append(dict(phase=phase,weighting=name,baseline=baseline,full=a.mse,reference=b.mse,gain=100*(1-a.mse/b.mse),mean_share=(a.mean_field-b.mean_field)/(a.mse-b.mse)))
    pd.concat(records).to_csv(HERE/'well_duplicate_sensitivity.csv',index=False)
    pd.DataFrame(for_comparison).to_csv(HERE/'well_duplicate_gains.csv',index=False)
if __name__=='__main__':run()
