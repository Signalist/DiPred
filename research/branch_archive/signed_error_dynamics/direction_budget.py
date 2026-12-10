"""Post-scoring scalar projection; uses the evaluation labels only for diagnosis."""
import pandas as pd
from signed_model import ROOT

def main():
    leads=pd.read_csv(ROOT/'leads.csv')
    arms=['moving_phase','fixed_phase','envelope','phase_driven','phase_q_label']
    df=leads[leads.arm.isin(arms)].copy()
    df['segment']=pd.cut(df.lead,[0,1,5,10,20],labels=['1','2-5','6-10','11-20'])
    cols=['error_power','alignment','energy','net']
    short=df.groupby(['split','arm','segment'],observed=True)[cols].mean().reset_index()
    full=df.groupby(['split','arm'])[cols].mean().reset_index().assign(segment='all')
    diag=pd.concat([short,full],ignore_index=True)
    diag['oracle_scale']=diag.alignment/(2*diag.energy)
    diag['oracle_gain']=100*diag.alignment**2/(4*diag.energy*diag.error_power)
    diag['actual_gain']=100*diag.net/diag.error_power
    diag.to_csv(ROOT/'oracle_rescaling.csv',index=False)
if __name__=='__main__':
    main()
