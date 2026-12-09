"""Attach scientific parents and measured matched contrasts to native trial commits."""
from .common import *
from research.transfer180.summarize import paired

def contrast(task,n):
    controls={'exact':'readout_cum','frozen':'readout_cum','last':'readout_cum','prefix':'last','window':'last',
        'prefix_half':'prefix','prefix_two':'prefix_half','prefix_warm':'prefix_half','last_exact':'last','repeat2':'readout_cum','duplicate_exact':'exact',
        'B3_original':'B3_frozen','B3_seq':'B3_original','B3parent_frozen':'frozen','B3parent_cum':'B3parent_frozen','B3_frozen':'patch72',
        'shared_frozen':'frozen','shared_cum':'shared_frozen','prior_support':'readout_cum','prior_next':'prior_support',
        'basis_support':'readout_cum','basis_next':'basis_support','basis_next_frozen':'frozen','basis_direct':'basis_next_frozen',
        'state_current':'A2-spectral','state_mean':'state_current','state_order':'state_mean'}
    if n in controls:return controls[n]
    if n.startswith('fit_'):return 'fit_zero' if n!='fit_zero' else 'simple72'
    return REF[task]

def decision():
    ledger=load(RESULTS/'lineage.json');result=[]
    for r in ledger:
        if r['task']=='mechanism':
            result.append(dict(**r,control='chronological vs reversed mature statistics',role='retrospective invariance'));continue
        t=r['task'];n=r['node'];control=contrast(t,n)
        item=dict(**r,control=control)
        for stage in ('outer','numerical'):
            base=RESULTS/stage/t
            tab=pd.read_csv(base/'trajectory-seed.csv.gz').groupby(['domain','file','arm']).mse.mean().unstack('arm')
            test=paired(tab,n,control)[-1]
            summary=pd.read_csv(base/'summary.csv').set_index('arm').loc[n]
            item[stage]=dict(J=summary.J,worst=summary.worst,absolute=summary.absolute_ratio,paired_gain=test['gain'],
                    interval=[test['low'],test['high']],retained_on_development=r['outcome']=='keep')
        item['evidence_role']=({'anchor':'information under matched retraining','state':'initial versus rolling physical state',
                              'parents':'parent/space/rule decomposition','learn':'nested prior or representation objective',
                              'solvers':'support set, state inheritance and degree of solve'})[r['run'].split('-remaining-')[0]]
        result.append(item)
    save(RESULTS/'evidence.json',result)
if __name__=='__main__':decision()
