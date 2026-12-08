"""Aggregate by full trajectory first. Raw diagnostics retain block, origin and file identifiers."""
import pandas as pd
from .data import OUT,ROLES
from .summarize import interval


def balanced(df,groups,values):
    return df.groupby(groups+['file'])[values].mean().groupby(level=groups).mean().reset_index()


def main():
    tables={}
    def push(name,d,role,proto):
        tables.setdefault(name,[]).append(d.assign(role=role,protocol=proto))
    for role in ROLES:
        for proto in ('A','B'):
            d=pd.read_csv(OUT/f'{role}-{proto}-states.csv.gz')
            vals=[c for c in d if c not in ['file','start','re','block','field','role','protocol']]
            s=balanced(d,['field'],vals)
            for k in (1,5,10):
                s[f'skill{k}']=100*(1-s[f'latent_mse_{k}']/s[f'persist_mse_{k}'])
            s['boundary_skill']=100*(1-s.boundary_mse/s.boundary_persist)
            push('latent',s,role,proto)
            d=pd.read_csv(OUT/f'{role}-{proto}-complement.csv.gz')
            items=[]
            for op in ('time','dx','dy','low_k','high_k','low_t','high_t'):
                col=[k for k in d if k.startswith(op+'_')]
                g=d.groupby('file')[col].mean().mean()
                items.append(dict(operator=op,**{k[len(op)+1:]:v for k,v in g.items()},
                                  cross_over_R=g[op+'_2BR']/g[op+'_R']))
            push('algebra',pd.DataFrame(items),role,proto)
            d=pd.read_csv(OUT/f'phase-{role}-{proto}.csv.gz')
            s=balanced(d,['model','split'],['mse','baseline'])
            push('phase',s.assign(gain=100*(1-s.mse/s.baseline)),role,proto)
            d=pd.read_csv(OUT/f'information-{role}-{proto}.csv.gz')
            for clock,subset in [('cold',d[d.block==1]),('warm',d[d.block>1])]:
                push('information',balanced(subset,['n','arm'],['mse','dynamic']).assign(clock=clock),role,proto)
            d=pd.read_csv(OUT/f'prob-{role}-{proto}.csv.gz')
            push('probability',balanced(d,['arm'],['crps','point_mae','range_coverage','range_width']),role,proto)
            byfile=d.groupby(['file','arm']).crps.mean().unstack()
            comparisons=[dict(target=a,reference=b,**interval(byfile[a],byfile[b])) for a,b in
                         [('physical','reference'),('physical','TS'),('reference','TS')]]
            push('probability-contrasts',pd.DataFrame(comparisons),role,proto)
            d=pd.read_csv(OUT/f'fork-{role}-{proto}.csv.gz')
            s=[]
            for phase,sub in [('root',d[d.block==5]),('next',d[d.block==6]),('following3',d[d.block>5])]:
                for endpoint in ('issued','native'):
                    sub2=sub[sub.arm==endpoint].groupby(['fraction','file']).mse.mean().unstack(0)
                    for frac in (.5,1.):
                        s.append(dict(phase=phase,endpoint=endpoint,fraction=frac,
                                      absolute_gain=(sub2[0]-sub2[frac]).mean(),**interval(sub2[frac],sub2[0])))
            push('fork',pd.DataFrame(s),role,proto)
            if proto=='A':
                issued=pd.read_csv(OUT/f'pulse-{role}-A-blocks.csv.gz')
                raw=pd.read_csv(OUT/f'pulse-{role}-A-native.csv.gz')
                pulse=[]
                for endpoint,df,sl in [('issued180',issued,issued.block>0),('issued_tail',issued,issued.block>5),
                                       ('native_tail',raw,raw.block>5)]:
                    f=df[sl].groupby(['arm','file']).mse.mean().unstack(0)
                    for a in ('physical','conditioned','direct','residual','scrambled'):
                        for ref in (['reference','conditioned','direct','residual','scrambled'] if a=='physical' else ['reference']):
                            pulse.append(dict(endpoint=endpoint,target=a,reference=ref,mse=f[a].mean(),**interval(f[a],f[ref])))
                push('pulse',pd.DataFrame(pulse),role,proto)
            if role=='selection':
                d=pd.read_csv(OUT/f'parameter-grad-{proto}.csv.gz')
                d['improved']=(d.mse_change<0).astype(float)
                push('paramgrad',balanced(d,['constraint','step'],['cosine','between','dot','mse_change','improved']),role,proto)
                d=pd.read_csv(OUT/f'{role}-{proto}-gradients.csv.gz')
                changes=[k for k in d if k.startswith('mse_change')]
                push('fieldgrad',balanced(d,['constraint'],['dot','cosine','optimal_signed_rms']+changes),role,proto)
                d=pd.read_csv(OUT/f'efficiency-{proto}.csv.gz')
                push('efficiency',balanced(d,['n','arm'],['mse','dynamic']),role,proto)
    for name,t in tables.items():
        pd.concat(t).to_csv(OUT/f'table-{name}.csv',index=False)

if __name__=='__main__':
    main()
