"""Can a legal, train-defined texture stratum identify useful displacement directions?"""
import torch
import pandas as pd
from geometry import ROOT,ROLES,panel,baselines,split,shift,correction,dump
from signals import summarize,design,Head

@torch.no_grad()
def run():
    base=baselines()
    weights=torch.load(ROOT/'probe/full_b_shift.pt',map_location='cuda')
    model=Head(len(weights['mu'])).cuda()
    model.load_state_dict(weights['model'])
    results=[]
    for role in ROLES:
        data=panel(role,base)
        field=data['field']
        def texture(z):
            dx=split(shift(z,1,0)-z)
            dy=split(shift(z,0,1)-z)
            return (dx.square()+dy.square()).mean((-1,-2,-3))
        strength=torch.cat([texture(z) for z in field.split(12)])
        if role=='fit':
            threshold=strength.median().item()
            dump(ROOT/'texture_split.json',dict(train_median=threshold,unit='physical velocity squared'))
        head=model((design(summarize(data['f']),'full')-weights['mu'])/weights['sd'])
        truth=torch.load(ROOT/f'oracle_{role}.pt')['b_shift'].cuda()
        for i in range(0,len(head),12):
            sl=slice(i,i+12)
            q=head[sl]
            ideal=truth[sl]
            e=split(data['y'][sl]-data['b'][sl])
            legal=split(correction(field[sl],q,'shift'))
            oracle=split(correction(field[sl],ideal,'shift'))
            forward=(q*ideal).sum(-1)
            active=ideal.square().sum(-1)>0
            metrics=torch.stack((torch.ones_like(forward),e.square().mean((-1,-2,-3)),
                (2*e*legal-legal.square()).mean((-1,-2,-3)),
                (2*e*oracle-oracle.square()).mean((-1,-2,-3)),active.float(),
                ((forward>0)&active).float(),(ideal.abs().amax(-1)==1).float()),-1)
            for name,mask in [('low',strength[sl]<=threshold),('high',strength[sl]>threshold)]:
                sums=(metrics*mask[...,None]).sum((1,2,3)).cpu().numpy()
                for row,v in zip(data['rows'][sl],sums):
                    results.append(dict(split=role,stratum=name,**row,**dict(zip(
                        ['tiles','error_sum','legal_credit','oracle_credit','active','correct_halfplane','boundary'],v))))
    pd.DataFrame(results).to_csv(ROOT/'visibility.csv',index=False)
if __name__=='__main__':run()
