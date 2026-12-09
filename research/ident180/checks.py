"""Train-only verification of nested readouts, SPD priors, derivatives and matched solve degree."""
from .bfit import bank,adapt_prior,Estimator
from .estimator import update_rule,transform
from .common import *
def check():
    out=[]
    for seed in SEEDS:
        setup(seed);net=Estimator(seed);z=bank(seed,'train');base=net.base.double();prior=net.prior.double()
        hist=[(z['g'][0,k,...,:6,:6].double(),z['q'][0,k,...,:6].double()) for k in range(4)]
        run=lambda mode: update_rule(mode,hist,base,base,prior)
        one=run('prefix_half');two=run('prefix_two');sol=run('exact')
        half=(one-(base+sol)/2).abs().max().item();quarter=(two-(base+3*sol)/4).abs().max().item()
        assert max(half,quarter)<1e-9
        assert torch.equal(adapt_prior(prior,torch.zeros_like(base)),prior)
        x=torch.randn(2,20,6,12,device='cuda',dtype=torch.float64)
        zero=torch.zeros(2,1,6,6,device='cuda',dtype=torch.float64);assert torch.equal(x,transform(x,zero))
        direction=torch.randn_like(base);direction/=direction.norm();a=torch.zeros((),device='cuda',dtype=torch.float64,requires_grad=True)
        g,q=hist[-1]
        def loss(v):
            p=adapt_prior(prior,v*direction);t=update_rule('cum',[(g,q)],base,base,p)
            return t.square().sum()
        grad=torch.autograd.grad(loss(a),a)[0];eps=1e-4;finite=(loss(a+eps)-loss(a-eps))/(2*eps)
        assert torch.isclose(grad,finite,rtol=1e-5,atol=1e-8)
        learned=[]
        for kind in ['prior_next','prior_support']:
            p=torch.load(parameters('B',kind,seed)/'model.pt')['prior'].double()
            learned.append(float(torch.linalg.eigvalsh(p).min()))
        assert min(learned)>0
        out.append(dict(seed=seed,half_max=half,two_step_max=quarter,identity_basis=True,identity_prior=True,
            directional_derivative=float(grad),finite_difference=float(finite),minimum_learned_prior_eigenvalue=min(learned)))
    save(CACHE/'checks.json',out)
if __name__=='__main__':check()
