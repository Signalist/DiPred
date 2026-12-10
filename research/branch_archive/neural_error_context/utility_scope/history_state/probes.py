"""Use the same capacity-limited train-only residual probe on two different forecast families."""
import pandas as pd,numpy as np
from local_paths import ROOT,device,torch,probabilities
from evidence import bundle
from operator_net import scale


def values(a,rows,idx,target,kind,subsample):
    x,y,s,q,z,b,bi,r2,mo=[a[k][idx].cuda() for k in ('x','y','s','q','transition','anchor','bias','err2','motion')]
    center=z if target=='own' else b
    sd=scale(x)[1];error=y-center
    # Build local lead bands in physical units, shared normalized features use a common sd.
    shared=[sd,(mo/sd).asinh()*sd,(r2/sd.square()).log1p()*sd]
    if kind!='raw':
        v=bi/sd
        if kind=='wrong':v=v.flip(2).roll((6,9),(-2,-1))
        shared.append(v.asinh()*sd)
    # A small unconditional readout includes legal disagreement at the actual lead.
    fixed=torch.cat(shared,2)
    if subsample:
        xx=slice(1,None,4);yy=slice(2,None,4)
    else:xx=slice(None);yy=slice(None)
    base=fixed[...,xx,yy].unsqueeze(2).expand(-1,-1,20,-1,-1,-1)
    current=[((v-center)/sd).asinh()*sd for v in (s,q)]
    feat=torch.cat([base,*[v[...,xx,yy].unsqueeze(3) for v in current]],3)
    return feat.flatten(-2),error[...,xx,yy].flatten(-2)


def main():
    device();cache={r:bundle(r) for r in ('fit','sim_fit','source_selection','sim_validation')};records=[];coeff={}
    for target in ('A','own'):
        for kind in ('raw','signed','wrong'):
            gram=None;rhs=None
            for role in ('fit','sim_fit'):
                d=cache[role];pr=torch.tensor(.5*probabilities(d['rows']),device='cuda',dtype=torch.double)
                for i in range(0,len(pr),6):
                    sl=slice(i,i+6);f,er=values(d['inputs'],d['rows'],sl,target,kind,True);f=f.double();er=er.double()
                    a=torch.einsum('n,nctfp,nctgp->ctfg',pr[sl],f,f)/f.size(-1);v=torch.einsum('n,nctfp,nctp->ctf',pr[sl],f,er)/f.size(-1)
                    if gram is None:gram=torch.zeros_like(a);rhs=torch.zeros_like(v)
                    gram+=a;rhs+=v
            ridge=1e-3*gram.diagonal(dim1=-2,dim2=-1).mean(-1).clamp_min(1e-12)
            cf=torch.linalg.solve(gram+ridge[...,None,None]*torch.eye(gram.size(-1),device='cuda'),rhs[...,None]).squeeze(-1).float()
            coeff[target,kind]=cf.cpu()
            for role in ('source_selection','sim_validation'):
                d=cache[role];meta=d['rows']
                for i in range(0,len(meta),4):
                    sl=slice(i,i+4);f,er=values(d['inputs'],meta,sl,target,kind,False);p=torch.einsum('ctk,nctkp->nctp',cf,f)
                    by=torch.stack((er.square().mean((1,3)),(p-er).square().mean((1,3)),p.square().mean((1,3)),(p*er).mean((1,3))),-1).cpu().tolist()
                    for m,seq in zip(meta[sl],by):
                        for lead,s in enumerate(seq):records.append(dict(**m,role=role,target=target,features=kind,lead=lead+1,base=s[0],mse=s[1],energy=s[2],dot=s[3]))
    df=pd.DataFrame(records);df.to_csv(ROOT/'probe_leads.csv.gz',index=False);df.groupby(['target','features','role','domain','file'])[['base','mse','energy','dot']].mean().groupby(level=[0,1,2,3]).mean().to_csv(ROOT/'probe_domains.csv')
    torch.save(coeff,ROOT/'probe_coefficients.pt')
if __name__=='__main__':main()
