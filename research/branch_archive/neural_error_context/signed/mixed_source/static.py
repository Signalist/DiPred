"""Exact source-optimal physical-MSE convex combination, separately per lead and component."""
import itertools,json
import numpy as np,pandas as pd
from io_mixed import HERE,get,device,torch
from fit_mixed import probabilities

def solve(gram):
    out=np.zeros((*gram.shape[:2],4))
    for c in range(2):
        for t in range(20):
            g=gram[c,t];best=np.inf
            for size in [1,2,3,4]:
                for subset in itertools.combinations(range(4),size):
                    ix=list(subset);ss=g[np.ix_(ix,ix)];p=np.linalg.pinv(ss,rcond=1e-12)@np.ones(size)
                    if p.sum()<1e-15:continue
                    p=p/p.sum();w=np.zeros(4);w[ix]=p
                    if p.min()>=-1e-10 and w@g@w<best:best=w@g@w;out[c,t]=w
    assert np.allclose(out.sum(-1),1);return out
@torch.no_grad()
def main():
    device();gg={}
    for role in ['fit','sim_fit']:
        d=get(role);a=d['inputs'];w=torch.as_tensor(probabilities(d['rows']),device='cuda',dtype=torch.double);g=0.
        for i in range(0,len(w),5):
            sl=slice(i,i+5);y=a['y'][sl].cuda();er=torch.stack([a[k][sl].cuda()-y for k in ('q','h','e','s')],3).flatten(-2).double();g+=torch.einsum('n,nctkp,nctjp->ctkj',w[sl],er,er)/er.shape[-1]
        gg[role]=g.cpu().numpy()
    weights={k:solve(g) for k,g in [('original',gg['fit']),('mixed',.5*(gg['fit']+gg['sim_fit']))]};(HERE/'static_coefficients.json').write_text(json.dumps({k:v.tolist() for k,v in weights.items()})+'\n');results=[]
    # Reopened geometry outcomes remain disabled up to the first complete source lock.
    roles=['source_selection','sim_validation']
    if (HERE/'first_freeze.json').exists():roles+=['confirm','reserve','foil','settings','paired']
    for role in roles:
        data=get(role);a=data['inputs']
        for j in range(0,len(data['rows']),6):
            sl=slice(j,j+6);fields=torch.stack([a[k][sl].cuda() for k in ('q','h','e','s')],3);y=a['y'][sl].cuda()
            for mix,w in weights.items():
                pred=torch.einsum('nctkhw,ctk->ncthw',fields,y.new_tensor(w));err=(pred-y).square().mean((1,3,4)).cpu().tolist();
                for row,leads in zip(data['rows'][sl],err):results.extend(dict(**row,role=role,mixture=mix,lead=t+1,mse=v) for t,v in enumerate(leads))
    df=pd.DataFrame(results);df.to_csv(HERE/'static_leads.csv.gz',index=False);df.groupby(['role','domain','mixture','file']).mse.mean().groupby(level=[0,1,2]).mean().to_csv(HERE/'static_scores.csv')
if __name__=='__main__':main()
