"""One trajectory on physical history; returns field and predicted local B−T utility."""
import os,sys
from pathlib import Path
if __name__=='__main__' and os.environ.get('DIPRED_SENS_READY')!='1':
    entry=Path(__file__).resolve()
    os.execvpe('bash',['bash','-c','source "$1" && shift && exec "$@"','sensitivity',str(entry.parent/'env.sh'),sys.executable,str(entry),*sys.argv[1:]],dict(os.environ,DIPRED_SENS_READY='1'))
import argparse,json,numpy as np,torch
from torch.nn import functional as F
from sv_paths import HERE,sha
from issue import Issue
from native_vjp import Sensitivity
from tangent import tangent
from features import enc,output
from fit import apply
from fit_tangent import design_j,use
from issue_matched import MatchedAffineIssue
from seven_bank import SevenBank
from state_data import pack,unpack,UNIT,acquire

class SensitivityIssue:
    def __init__(self,mode='vjp'):
        if mode not in ('vjp','jvp','physical','affine'):raise ValueError(mode)
        self.mode=mode;self.engine=Issue('strong');self.native=self.engine.native;self.graph=Sensitivity(self.native);self.bank=SevenBank();self.stack=MatchedAffineIssue(2400,42)
        if mode!='affine':
            file='tangent_readouts.pt' if mode=='jvp' else 'readouts.pt'
            reg=json.loads((HERE/'source_lock.json').read_text());assert sha(HERE/file)==reg[file]
            d=torch.load(HERE/file,map_location='cpu');self.model=d[{'jvp':'jvp_basis','vjp':'native','physical':'physical'}[mode]]
    def dual(self,x):
        stages=[]
        def hook(layer,args,prediction):
            with torch.no_grad():
                if not stages:stages.append(None);return
                val=torch.autograd.forward_ad.unpack_dual(args[0]).primal
                p=torch.autograd.forward_ad.unpack_dual(prediction).primal
                k=val.shape[1]//2;conv=F.conv2d(val[:,:k],layer.weight[:,:k].contiguous(),padding=layer.padding)
                stages.append((p.unflatten(1,(2,20)),(2*conv-p).unflatten(1,(2,20))))
        reg=self.native.net.net.out.register_forward_hook(hook)
        try:b,j=tangent(self.native,x)
        finally:reg.remove()
        assert len(stages)==4
        feat=[(x-self.native.mean)/self.native.std,(b-self.native.mean)/self.native.std,(x-x[:,:,-1:])/UNIT,(b-x[:,:,-1:])/UNIT]
        feat.extend(v for step in stages[1:] for v in step)
        return b,j,torch.cat([pack(v) for v in feat],-1)
    def predict(self,x,return_utility=False):
        if x.ndim==4:x=x[None]
        if x.shape[1:]!=(2,20,32,64):raise ValueError('Expected a physical velocity window [B,2,20,32,64]')
        if self.mode=='vjp':
            with torch.inference_mode(False),torch.enable_grad():
                x=x.clone();h,b,feat=self.graph.graph(x,True)
                with torch.no_grad():
                    direct=self.engine.direct((feat-self.engine.norm['mean'])/self.engine.norm['scale'])[0]
                    bank=self.bank(x,b.detach(),b.detach()+UNIT*unpack(direct));base=self.stack.from_fields(x,bank)
                adj=self.graph.adjoints(h,b,bank)
        else:
            with torch.inference_mode(False),torch.no_grad():
                x=x.clone()
                if self.mode=='jvp':b,j,feat=self.dual(x)
                else:b,feat,_,_=acquire(self.native,x)
                direct=self.engine.direct((feat-self.engine.norm['mean'])/self.engine.norm['scale'])[0];bank=self.bank(x,b,b+UNIT*unpack(direct));base=self.stack.from_fields(x,bank)
                if self.mode=='affine':return base
                adj=x.new_zeros(len(x),2,2,5,*x.shape[-2:])
        with torch.no_grad():
            p,s,known,_,_=enc(x,bank,base,adj)
            if self.mode=='jvp':
                raw,_,vals=design_j(j,base,bank,'jvp_basis',known['scale']);a,k,c,u=use(self.model,torch.cat((p,vals),-1),known)
                pred=output(a,k,base,bank)+c.repeat_interleave(5,2).repeat_interleave(8,3).repeat_interleave(8,4)*raw
            else:a,k,u=apply(self.model,p,s,known);pred=output(a,k,base,bank)
            return (pred,u) if return_utility else pred
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('observed');ap.add_argument('output');ap.add_argument('--mode',choices=['physical','vjp','jvp','affine'],default='vjp');a=ap.parse_args();x=torch.tensor(np.load(a.observed,allow_pickle=False),device='cuda',dtype=torch.float32);np.save(a.output,SensitivityIssue(a.mode).predict(x).cpu().numpy())
