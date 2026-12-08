"""Audit the gradient of a real issued correction through the following physical window."""
import torch
from .registry import *

def run():
    setup(42);native=Native();head=Closed(42);out=[]
    for domain in DOMAINS:
        row=next(v for v in episodes('train') if v['domain']==domain);obs=Observations(row)
        h=obs.h;b=native(h);s=torch.zeros_like(h);c=head.delta(h,b,h,s,0);y=obs.label(1)
        def loss(a,route):
            h2=b+(1+a)*c
            if route=='stop':h2=h2.detach()
            b2=differentiable(native,h2) if route=='full' else native(h2)
            z=b2+head.delta(h2,b2,h,s,1)
            return (z-y).double().square().mean()
        a=h.new_zeros((),requires_grad=True)
        full=torch.autograd.grad(loss(a,'full'),a)[0].item()
        bypass=torch.autograd.grad(loss(a,'no-native-gradient'),a)[0].item()
        assert not loss(a,'stop').requires_grad
        with torch.no_grad():
            errors=[]
            for eps in (.01,.003,.001):
                fd=((loss(a+eps,'full')-loss(a-eps,'full'))/(2*eps)).item()
                errors.append(dict(eps=eps,finite_difference=fd,abs_error=abs(fd-full)))
        assert min(r['abs_error'] for r in errors)<max(2e-7,.035*abs(full))
        out.append(dict(domain=domain,file=row['file'],next_loss_full=full,next_corrector_direct_input=bypass,
                        through_native=full-bypass,stopped=0.,finite_differences=errors))
    save(RESULTS/'gradient-paths.json',out)
if __name__=='__main__':run()
