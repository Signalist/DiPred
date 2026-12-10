"""Replay a real source window to check the bandwise full-field loss and control shapes."""
import json
import torch
from band_train import analyse,coeff,blocks,BandHead,deploy,ROOT,iterdata,prior_fields,SpectralHistory,Reference,frozen,device
@torch.inference_mode()
def run():
    device();d,rows=next(iter(iterdata('source_selection')));x,b,v,y=[d[k][:2].cuda() for k in ['x','b','v','y']]
    h0=SpectralHistory();h,e=prior_fields(h0.hist,x);s=h0.from_prior(x,h,e);q=Reference()(x,b,v);a=frozen()(x,q,h,e,s)
    by,(mat,zones)=analyse(x,q,s,a,False);target=coeff(blocks(y-a),mat);f=torch.stack([g[0] for g in by],-2)
    result={}
    torch.manual_seed(42)
    for name in ('signed','band','blend','square'):
        n=BandHead(name).cuda();n.net[-1].weight.normal_(0,.06);c=n(f)
        z=0.
        for i,((_,p),zone) in enumerate(zip(by,zones)):
            error=target[...,zone].flatten(-2)-(c[...,i,:,None]*p).sum(-2)
            z=z+error.square().sum(-1)/128
        pp=deploy(n,by,(mat,zones),a);result[name]=float((z.mean()-(y-pp).square().mean()).abs())
    result['transform_error']=float((mat.T@mat-torch.eye(8,device=x.device)).abs().max())
    result['per_group_spatial_modes']=[int(g.sum()) for g in zones]
    result['source_files']=[z['file'] for z in rows[:2]]
    (ROOT/'band_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    assert max(result[k] for k in ['signed','band','blend','square'])<1e-9
if __name__=='__main__':run()
