"""Fit physical global reference weights, then lock source-selected architectures/seeds."""
import hashlib
import json
import numpy as np
from risk_net import HERE,PrefixRisk,torch
from train_rel import batch
from fit_state import device,probability
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
@torch.inference_mode()
def global_weights():
    x,q,y,meta=batch('fit')
    dm=x[:,:,-1:]-x.mean(2,keepdim=True)
    dq=q-x.mean(2,keepdim=True)
    yy=y-x.mean(2,keepdim=True)
    p=torch.as_tensor(probability(meta),device=x.device,dtype=torch.float64)
    moments=[torch.einsum('n,nct->ct',p,v.mean((-1,-2)).double()).cpu().numpy()
             for v in (dm.square().expand_as(dq),dq.square(),dm*dq,yy*dm,yy*dq)]
    a,b,c,u,v=moments
    out=np.zeros((2,20,2))
    for k in range(2):
        for t in range(20):
            mat=np.array([[a[k,t],c[k,t]],[c[k,t],b[k,t]]]);vector=np.array([u[k,t],v[k,t]])
            ac=np.clip(vector[0]/max(mat[0,0],1.e-16),0,1);bc=np.clip(vector[1]/max(mat[1,1],1.e-16),0,1)
            border=np.clip((vector[0]-vector[1]+mat[1,1]-mat[0,1])/max(mat[0,0]+mat[1,1]-2*mat[0,1],1.e-16),0,1)
            options=[(ac,0),(0,bc),(border,1-border)]
            both=np.linalg.solve(mat+np.eye(2)*1.e-18,vector)
            if both.min()>=0 and both.sum()<=1:options.append(tuple(both))
            out[k,t]=min(options,key=lambda w:np.array(w)@mat@np.array(w)-2*np.array(w)@vector)
    return out.tolist()
def main():
    device()
    arms=['risk','free','plain','global','history','population'];fixed={}
    for name in arms:
        for seed in ([42,43,44] if name in ('risk','free') else [42]):
            path=HERE/f'{name}_{seed}.pt'
            ck=torch.load(path,map_location='cpu')
            assert ck['arm']==name and ck['seed']==seed
            a,b,c=ck['scores'];score=.5*np.log(a)+.25*np.log(b)+.25*np.log(c)
            fixed[f'{name}_{seed}']=dict(source_score=float(score),metrics=[a,b,c],step=ck['step'],filename=path.name,sha256=sha(path))
    base=HERE/'plain_42_nominal.pt';ck=torch.load(base,map_location='cpu')
    fixed['plain_nominal_42']=dict(filename=base.name,step=ck['step'],metrics=ck['scores'],sha256=sha(base))
    selected=min(['risk','free'],key=lambda m:np.mean([fixed[f'{m}_{s}']['source_score'] for s in [42,43,44]]))
    out=dict(source_selected=selected,models=fixed,global_weights=global_weights(),rule='fixed composite mean over optimization seeds; select risk/free only',
             opened_development_only=['confirm','foil'],unopened_settings=False)
    path=HERE/'freeze.json'
    if path.exists() and out!=json.loads(path.read_text()):raise ValueError('Source freeze drift')
    path.write_text(json.dumps(out,indent=2)+'\n')
    print(selected,flush=True)
if __name__=='__main__':main()
