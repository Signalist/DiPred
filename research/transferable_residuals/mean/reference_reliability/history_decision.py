"""Attach a prespecified refit without modifying the original signed-trend source release."""
import json
from lock_child import HERE,weight
if __name__=='__main__':
    d=json.loads((HERE/'trend_issuance.json').read_text());d['models']['trend_hist_direct_42']=weight('trend_hist_direct',42)
    f=HERE/'history_issuance.json'
    if f.exists() and json.loads(f.read_text())!=d:raise ValueError('history refit changed')
    f.write_text(json.dumps(d,indent=2)+'\n')
