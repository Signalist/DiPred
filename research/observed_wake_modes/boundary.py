"""What explains the large first-lead improvement of the generic local readout?"""
import pandas as pd
import torch
from modes import ROOT,Readout,physical,flatten_time
from prepare import CACHE,ROLES
from fit_state import device,probability


@torch.inference_mode()
def main():
    device()
    net=Readout().cuda()
    ck=torch.load(ROOT/'pixel_full_42.pt')
    net.load_state_dict(ck['model'])
    rows=[]
    trained={}
    for role in ROLES:
        data=torch.load(CACHE/(role+'.pt'))
        first_order=[]
        for i in range(0,len(data['rows']),8):
            sl=slice(i,i+8)
            px=data['pixel_features'][sl].cuda()
            learned=flatten_time(physical(net(px/ck['scale']),None)).double()
            h,b=physical(px[:,:,0],None),physical(px[:,:,1],None)
            base,raw,y=[data[k][sl].cuda() for k in ('direct','native','truth')]
            error=flatten_time(y-base).double()
            pullback=flatten_time(h[:,:,-1:]-b-(base-raw))
            slope=flatten_time(h[:,:,-1:]-h[:,:,-2:-1]).expand_as(pullback)
            prevslope=flatten_time(h[:,:,-2:-1]-h[:,:,-3:-2]).expand_as(pullback)
            mat=torch.stack((pullback,slope,prevslope),2).double()
            gram=(mat@mat.transpose(2,3))/mat.size(-1)
            cross=(mat@error.unsqueeze(-1)).squeeze(-1)/mat.size(-1)
            dc=(mat@learned.unsqueeze(-1)).squeeze(-1)/mat.size(-1)
            loss=error.square().mean(-1)
            dm=learned.square().mean(-1)
            yd=(2*learned*error).mean(-1)
            first_order.append((gram,cross,dc,loss,dm,yd))
        G,C,D,L,E,A=[torch.cat([v[k] for v in first_order]) for k in range(6)]
        for name,indices in dict(pullback=[0],observed_step=[1],two_observed_steps=[1,2],pullback_and_step=[0,1]).items():
            g=G[:,:,indices][:,:,:,indices]
            c=C[:,:,indices]
            dc=D[:,:,indices]
            eye=torch.eye(len(indices),device='cuda')
            if role=='fit':
                w=torch.tensor(probability(data['rows']),device='cuda')
                gram=torch.einsum('n,ntij->tij',w,g)
                cross=torch.einsum('n,nti->ti',w,c)
                trained[name]=torch.linalg.solve(gram+eye*(gram.diagonal(dim1=-2,dim2=-1).mean(-1)[:,None,None]*.001+1e-16),cross[:,:,None]).squeeze(-1)
            coef=trained[name]
            fitted_gain=2*(c*coef).sum(2)-torch.einsum('ti,ntij,tj->nt',coef,g,coef)
            # This projection uses the predicted update only. Its credit is its
            # dot product with 2e-d; the complement sums to the actual net gain.
            projected=torch.linalg.solve(g+eye*1e-15,dc.unsqueeze(-1)).squeeze(-1)
            part=(projected*(2*c-dc)).sum(2)
            vals=torch.stack((L,fitted_gain,A-E,part,A-E-part),-1).cpu().numpy()
            for row,v in zip(data['rows'],vals):
                rows.extend(dict(split=role,**row,mechanism=name,lead=t+1,mse=m,
                            fitted_gain=f,learned_gain=l,projected_credit=p,other_credit=o) for t,(m,f,l,p,o) in enumerate(v))
        print(role,flush=True)
    pd.DataFrame(rows).to_csv(ROOT/'boundary.csv.gz',index=False)

if __name__=='__main__':
    main()
