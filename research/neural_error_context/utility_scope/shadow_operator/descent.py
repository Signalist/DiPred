"""Backtrack a frozen neural Gauss–Newton update against actual observed physical suffix error."""
import argparse,pandas as pd,torch
from shadow_data import HERE,ROLES,device,get
from shadow_net import Shadow,blocks
from train_shadow import NAMES
class PositiveStep(Shadow):
    def fit_gate(self,support,targets,query):
        direction,loss,rhs,diag=super().fit_gate(support,targets,query)
        # In this frozen diagnostic 2*tanh(step)==1, exposing the unsigned GN proposal.
        scales=direction.new_tensor([0.,.125,.5,1.])
        costs=[]
        for t in scales:
            residuals=[]
            for z,y in zip(support,targets):
                e=self.predict_gate(z,z['prior']+t*direction)-y;residuals.append(blocks(e.unsqueeze(3)))
            costs.append(torch.cat(residuals,-2).square().mean((-1,-2)))
        errors=torch.stack(costs,-1);idx=errors.argmin(-1)
        assert torch.all(errors.gather(-1,idx[...,None]).squeeze(-1)<=errors[...,0]+1e-12)
        return scales[idx][...,None]*direction,loss,rhs,diag
@torch.inference_mode()
def main(strong):
    if strong:
        from strong_anchor import load
    else:load=get
    fold=HERE/'strong' if strong else HERE;ck=torch.load(fold/'adapt_42_900.pt')
    n=PositiveStep('adapt').cuda().eval();n.load_state_dict(ck['weights']);n.step.fill_(.5493061443340548)
    out=[]
    for role in ROLES[2:]:
        d=load(role);a=d['arrays'];meta=d['rows']
        for i in range(0,len(meta),5):
            sl=slice(i,i+5);x,b,f,g,h,y=[a[k][sl].cuda() for k in NAMES]
            sup=[n.operator(x[:,:,:cut],v) for cut,v in [(8,f),(12,g)]];q=n.operator(x,h);ys=[x[:,:,8:],x[:,:,12:]]
            update,_,_,_=n.fit_gate(sup,ys,q)
            before=torch.cat([n.predict_gate(z,z['prior'])-y0 for z,y0 in zip(sup,ys)],2);after=torch.cat([n.predict_gate(z,z['prior']+update)-y0 for z,y0 in zip(sup,ys)],2)
            z0=n.operator(x[:,:,:8],f[:,:,:4]);z1=sup[1];uu,_,_,_=n.fit_gate([z0],[x[:,:,8:12]],z1)
            p0=n.predict_gate(z1,z1['prior']);p1=n.predict_gate(z1,z1['prior']+uu);forecast=n(x,b,f,g,h)
            risk=lambda v:v.square().flatten(1).mean(1)
            full=torch.stack((risk(before),risk(after),risk(p0-ys[1]),risk(p1-ys[1]),risk(forecast-y),risk(update)),1).cpu().tolist()
            key=['support_before','support_after','next_before','next_after','mse','param2']
            for m,row in zip(meta[sl],full):out.append(dict(role=role,**m,**dict(zip(key,row))))
    frame=pd.DataFrame(out);frame.to_csv(fold/'positive_windows.csv',index=False);frame.groupby(['role','domain','file'])[key].mean().groupby(level=[0,1]).mean().to_csv(fold/'positive_domains.csv')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--strong',action='store_true');args=a.parse_args();device();main(args.strong)
