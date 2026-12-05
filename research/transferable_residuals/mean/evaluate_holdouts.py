"""Transfer of newly refitted correctors to two whole fit conditions excluded from fitting."""
import pandas as pd
from mean_model import HERE,torch,LocationShape
from evaluate_mean import Score
from summary import pair
from common import load
from fit_state import device
from law import Law
@torch.inference_mode()
def main():
    device();out=HERE/'fit_holdout'
    d=load('fit')
    ids=[j for j,r in enumerate(d['rows']) if r['re'] in (11420.,24204.)]
    z,e,v=[d[k][ids].cuda() for k in ('z','e','base')]
    rows=[d['rows'][j] for j in ids]
    law=Law('separable');s=torch.cat([law.scale(x) for x in z.split(8)])
    score=Score()
    for j in range(0,len(z),8):
        sl=slice(j,j+8)
        score.add(rows[sl],'strong',0,'base',torch.zeros_like(e[sl]),e[sl],v[sl])
    for p in sorted(out.glob('*_42_2250.pt')):
        ck=torch.load(p,map_location='cuda');arm=ck['arm']
        model=LocationShape(arm).cuda().eval()
        model.load_state_dict(ck['weights'])
        for j in range(0,len(z),8):
            sl=slice(j,j+8)
            loc=model.location(z[sl],s[sl])
            score.add(rows[sl],arm,42,'2250',loc,e[sl],v[sl])
    score.save('fit_holdout/hold')
    summary=pd.DataFrame(score.rows).groupby(['model','re','file']).mean(numeric_only=True)
    summary.groupby(level=[0,1]).mean().to_csv(out/'condition_summary.csv')
    methods=summary.index.get_level_values(0).unique()
    pairs=[]
    for m in methods:
        for r in ['strong','standard','standard_noscale','biv','cf_file','physical']:
            if r in methods and r!=m:
                pairs.append(dict(model=m,reference=r,**pair(summary.loc[r].mse,summary.loc[m].mse)))
    pd.DataFrame(pairs).to_csv(out/'paired.csv',index=False)
if __name__=='__main__':main()
