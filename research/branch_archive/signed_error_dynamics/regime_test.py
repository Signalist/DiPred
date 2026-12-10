"""Evaluate period and direction diagnostics without selecting operating groups."""
import pandas as pd
from signed_model import ROOT

def main():
    past=pd.read_csv(ROOT/'prefix_backtest.csv.gz')
    p=past.groupby(['split','file','lag'])[['persistence','transport']].mean()
    p['past_gain']=100*(1-p.transport/p.persistence)
    c=pd.read_csv(ROOT/'regimes.csv').set_index(['split','file'])
    c=c.join(p.past_gain.unstack('lag').add_prefix('prefix_gain_lag'))
    # Hold the dividing value fixed using only original fit files.
    cut=c.loc['fit'].prefix_gain_lag4.median()
    c['prefix_class']=c.prefix_gain_lag4>=cut
    c.to_csv(ROOT/'regime_prefix_test.csv')
    cols=['coherence','speed','corr_length','edge_share','old_gain','moving_gain','prefix_gain_lag4','prefix_gain_lag12']
    c.groupby(['split','prefix_class'])[cols].mean().to_csv(ROOT/'prefix_classes.csv')
    print('Fit median four-frame prefix skill (%)',cut,flush=True)
if __name__=='__main__':
    main()
