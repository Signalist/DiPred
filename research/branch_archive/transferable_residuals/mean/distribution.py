"""Supplementary fixed-law diagnostics for direct conditional means on source files only."""
import pandas as pd
from mean_model import HERE,restore,torch
from evaluate_mean import load_flow
from common import load
from fit_state import device
from law import Law,pin,patch
from queries import query,ROOT
from transport import draw
from scoring import empirical_crps

@torch.inference_mode()
def main():
    device();law=Law('separable');joint=Law('joint')
    zdata=load('source_selection');meta=zdata['rows']
    z,e=zdata['z'].cuda(),zdata['e'].cuda()
    unit=torch.load(ROOT/'audit_scalar.pt',map_location='cuda')['query_unit']
    centers={seed:restore('standard',seed,'selected' if seed==42 else 2250) for seed in (42,43,44)}
    flows={seed:load_flow(seed) for seed in centers}
    qs=[];fs=[]
    for j in range(0,len(z),2):
        x,y=z[j:j+2],e[j:j+2]
        s=law.scale(x)
        for run in range(3):
            key=665921+j*100+run
            prior=law.sample(s,32,torch.Generator(device='cuda').manual_seed(key))
            axis=joint.sample(s,32,torch.Generator(device='cuda').manual_seed(key))
            fields={('prior',0):prior,('axis',0):axis}
            for seed,m in centers.items():
                fields['direct_plus_prior',seed]=m.location(x,s)+prior
                fields['wide',seed]=draw(flows[seed],x,s,prior,4)
            qt=query(y)
            for (arm,seed),samples in fields.items():
                predictions=query(samples)
                lo,hi=torch.quantile(predictions,y.new_tensor([.05,.95]),dim=0)
                crps=empirical_crps(predictions,qt)
                vals=torch.stack([crps/unit,pin(qt,hi),hi-lo,((lo<=qt)&(qt<=hi)).float()],-1).cpu().tolist()
                for r,seq in zip(meta[j:j+2],vals):
                    qs.extend(dict(**r,model=arm,seed=seed,repeat=run,query=i+1,crps=c,pin95=p,width90=w,coverage90=h)
                              for i,(c,p,w,h) in enumerate(seq))
                lo,hi=torch.quantile(samples,y.new_tensor([.05,.95]),dim=0)
                flat=lambda t:t.flatten(1).mean(1)
                vals=torch.stack([flat(empirical_crps(samples,y)),flat(pin(y,hi)),flat(pin(y/s,hi/s)),
                    flat(hi-lo),flat(((lo<=y)&(y<=hi)).float())],-1).cpu().tolist()
                for r,seq in zip(meta[j:j+2],vals):
                    fs.append(dict(**r,model=arm,seed=seed,repeat=run,**dict(zip(['crps','pin95','standardized_pin95','width90','coverage90'],seq))))
    q=pd.DataFrame(qs)
    q.to_csv(HERE/'source_queries.csv.gz',index=False)
    f=pd.DataFrame(fs)
    f.to_csv(HERE/'source_marginals.csv.gz',index=False)
    q.groupby(['model','seed','query','re','file']).mean(numeric_only=True).groupby(level=[0,1,2]).mean().to_csv(HERE/'query_summary.csv')
if __name__=='__main__':main()
