"""File-level source strata and fixed observed-regime summaries for completed arms."""
import argparse,json
from pathlib import Path
import numpy as np,pandas as pd
from io_mixed import HERE
from fit_mixed import probabilities

def main(stage):
    df=pd.read_csv(HERE/f'{stage}_source_windows.csv.gz');names=['mse','q','h','empirical','spectral','center','field_energy','field_dot','q_weight'];g=df.groupby(['tag','role','domain','file'])[names].mean().reset_index();tab=g.groupby(['tag','role','domain'])[names].mean();tab.to_csv(HERE/(stage+'_source_domain.csv'));side=tab.groupby(level=[0,1]).mean();side.to_csv(HERE/(stage+'_source_side.csv'))
    # Standalone source-side rankings use equal per-domain and per-file risk. The registered
    # signed candidate still retains its original scientific comparison irrespective of rank.
    scores=side.mse.unstack();scores['primary_mixed_risk']=(scores.source_selection+scores.sim_validation)/2;scores.sort_values('primary_mixed_risk').to_csv(HERE/(stage+'_source_ranking.csv'))
    print(scores.assign(**{k:v for k,v in scores.items()}).sort_values('primary_mixed_risk').mul(1e6).round(2).to_string())
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',nargs='?',default='first');main(p.parse_args().stage)
