"""Two physical adjoints of the exact one-trajectory native rollout with detached legal directions."""
import time
import torch
from torch.nn import functional as F
from state_data import pack,unpack,UNIT

class Sensitivity:
    def __init__(self,native):
        self.native=native

    def graph(self,x,capture=False):
        native=self.native;x=x.detach().requires_grad_(True)
        stages=[];times=[]
        def count(module,inputs):times.append(int(inputs[1][0]))
        def observe(layer,args,prediction):
            with torch.no_grad():
                if not stages:stages.append(None);return
                v=args[0].detach();half=v.shape[1]//2
                first=F.conv2d(v[:,:half],layer.weight[:,:half].contiguous(),padding=layer.padding)
                stages.append((prediction.detach().unflatten(1,(2,20)),(2*first-prediction.detach()).unflatten(1,(2,20))))
        hk=native.net.net.register_forward_pre_hook(count)
        hk2=native.net.net.out.register_forward_hook(observe) if capture else None
        try:
            # Remove only the public no_grad wrapper, invoke the exact installed rollout implementation.
            base=native.net.rollout.__wrapped__(native.net,(x-native.mean)/native.std,sign=0)*native.std+native.mean
        finally:
            hk.remove()
            if hk2 is not None:hk2.remove()
        assert times==[99,66,33,0]
        feat=None
        if capture:
            with torch.no_grad():
                a=x.detach();b=base.detach()
                raw=[(a-native.mean)/native.std,(b-native.mean)/native.std,(a-a[:,:,-1:])/UNIT,(b-a[:,:,-1:])/UNIT]
                raw.extend(v for arr in stages[1:] for v in arr);feat=torch.cat([pack(v) for v in raw],-1)
        return x,base,feat

    @staticmethod
    def direction(bank,sl):
        diff=(bank[:,:,3,sl]-bank[:,:,2,sl]).detach()
        return diff/(diff.square().mean((1,2,3,4),keepdim=True)+1e-14).sqrt()

    @staticmethod
    def perturbations(x):
        displacement=x[:,:,-4:]-x[:,:,-5:-4]
        accel=x[:,:,-4:]-2*x[:,:,-5:-1]+x[:,:,-6:-2]
        return displacement.detach(),accel.detach()

    def adjoints(self,x,base,bank,latencies=None):
        dis,acc=self.perturbations(x);terms=[]
        for i,sl in enumerate((slice(0,5),slice(15,20))):
            u=self.direction(bank,sl)
            if latencies is not None:torch.cuda.synchronize();start=time.perf_counter()
            g,=torch.autograd.grad((base[:,:,sl]*u).sum(),x,retain_graph=i==0)
            if latencies is not None:torch.cuda.synchronize();latencies.append(time.perf_counter()-start)
            g=g.detach();z=g[:,:,-4:]
            # Input-coordinate attribution under the global objective direction. The spatial
            # and component mean of the first map equals the window-mean directional derivative.
            dots=[(z*dis).sum(2)/5,(z*acc).sum(2)/5]
            scale=(x.detach()-x.detach().mean(2,keepdim=True)).square().mean(2).clamp_min(1e-12).sqrt()
            terms.append(torch.stack([*dots,(z*dis).abs().sum(2)/5,z.square().mean(2).sqrt()*scale,
                                      g[:,:,:-4].square().mean(2).sqrt()*scale],2))
        return torch.stack(terms,2)
