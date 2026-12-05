"""X-only reference, no DiPred instance construction and no native denoising costs."""
import torch
from spectral_state import Transfer,terms,prior_fields,restore_parts,ROOT

class SpectralHistory:
    def __init__(self,seed=42,tag='orig'):
        self.hist=restore_parts('learned_risk',42)
        self.net=Transfer('x_only').cuda().eval()
        self.net.load_state_dict(torch.load(ROOT/f'spec_x_only_{tag}_{seed}.pt')['weights'])
    @torch.no_grad()
    def from_prior(self,x,h,e):
        base,f,p,r=terms(x,e,h,e)
        return e+torch.fft.irfft2(self.net(f,p)*r,s=x.shape[-2:],norm='ortho')
    @torch.no_grad()
    def __call__(self,x):
        h,e=prior_fields(self.hist,x)
        return self.from_prior(x,h,e)
