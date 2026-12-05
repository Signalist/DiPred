"""Offline use of held target to distinguish a weak parameter space from a poor inferred update."""
import argparse,torch,pandas as pd
from shadow_data import HERE,ROLES,get,device
from shadow_net import Shadow,lift,blocks
from train_shadow import NAMES

@torch.inference_mode()
def main(strong):
    folder=(HERE/'strong') if strong else HERE
    if strong:
        from strong_anchor import load
    else:load=get
    ck=torch.load(folder/'adapt_42_900.pt',map_location='cpu');model=Shadow('adapt').cuda().eval();model.load_state_dict(ck['weights']);records=[]
    for r in ROLES[2:]:
        d=load(r);a=d['arrays'];meta=d['rows']
        for i in range(0,len(meta),5):
            sl=slice(i,i+5);x,b,f,g,h,y=[a[k][sl].cuda() for k in NAMES];issued,_,adapted,raw,legal,_,_,_=model(x,b,f,g,h,True);native_term=issued-adapted
            st=model.operator(x,h);z=st['prior'];p0=raw+native_term
            deriv=st['amps']*(1-(st['hid']+lift(z)).tanh().square())*st['s'].unsqueeze(3)
            jac=blocks(deriv);err=blocks((y-p0).unsqueeze(3));gram=(jac.transpose(-1,-2)@jac)/jac.size(-2);rhs=(jac.transpose(-1,-2)@err)/jac.size(-2)
            ridge=.01*gram.diagonal(dim1=-2,dim2=-1).mean(-1,keepdim=True)+1e-10;eye=torch.eye(3,device=x.device)
            upper=torch.linalg.solve(gram+ridge[...,None]*eye,rhs).squeeze(-1)
            upper=2*(upper/2).tanh()
            sized=upper*(legal.norm(dim=-1,keepdim=True)/(upper.norm(dim=-1,keepdim=True)+1e-12))
            po=model.predict_gate(st,z+upper)+native_term;ps=model.predict_gate(st,z+sized)+native_term
            tensor=lambda v:v.square().flatten(1).mean(1)
            field=issued-p0;best=po-p0
            cos=(field*best).flatten(1).sum(1)/(field.flatten(1).norm(dim=1)*best.flatten(1).norm(dim=1)+1e-14)
            values=torch.stack((tensor(p0-y),tensor(issued-y),tensor(ps-y),tensor(po-y),tensor(legal),tensor(upper),cos),1).cpu().tolist()
            names=('before','issued','oracle_matched_latent_norm','oracle_bounded','issue_param2','oracle_param2','field_cosine')
            for rec,vs in zip(meta[sl],values):records.append(dict(role=r,**rec,**dict(zip(names,vs))))
    out=pd.DataFrame(records);out.to_csv(folder/'privileged_windows.csv',index=False);out.groupby(['role','domain','file'])[list(names)].mean().groupby(level=[0,1]).mean().to_csv(folder/'privileged_domains.csv')
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--strong',action='store_true');args=a.parse_args();device();main(args.strong)
