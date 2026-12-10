"""Issue complete fields from physical past observations using the frozen source finalist."""
import argparse
import json
import numpy as np
from budget_lib import HERE,WidthVelocity,restored,torch,draw
from issue import Issue

class BudgetIssue(Issue):
    def __init__(self,seed=42):
        super().__init__('correlated')
        frozen=json.loads((HERE/'budget_freeze.json').read_text())
        width=frozen['width']
        if seed==42:
            self.net=restored('correlated',width,'full',4800)
        elif seed==43:
            self.net=WidthVelocity(width).cuda().eval().requires_grad_(False)
            payload=torch.load(HERE/f'budget_correlated_{width}_full_seed43_4800.pt',map_location='cuda')
            self.net.load_state_dict(payload['weights'])
        else:
            raise ValueError('Available trained seeds: 42 or 43')

    @torch.inference_mode()
    def predict_antithetic(self,x,seed=42,members=32):
        if members<2 or members%2:
            raise ValueError('Paired point sampling requires a positive even member count')
        v,z=self._prepare(x)
        scale=self.law.scale(z)
        gen=torch.Generator(device=x.device).manual_seed(seed)
        starts=self.law.sample(scale,members//2,gen)
        obs=draw(self.net,z,scale,torch.cat([starts,-starts],0),4)
        return v+obs.mean(0)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('observed',help='Physical past [N,2,20,32,64] or [2,20,32,64] .npy')
    p.add_argument('output',help='Complete physical velocity fields [32,N,2,20,32,64] .npy')
    p.add_argument('--training-seed',type=int,default=42,choices=(42,43))
    p.add_argument('--sampling-seed',type=int,default=42)
    p.add_argument('--point-antithetic',action='store_true',help='Return one P estimate with 16 Gaussian pairs')
    p.add_argument('--point-members',type=int,choices=(2,4,8,16,32),default=32)
    args=p.parse_args()
    x=torch.as_tensor(np.load(args.observed,allow_pickle=False),device='cuda',dtype=torch.float32)
    issue=BudgetIssue(args.training_seed)
    x=x[None] if x.ndim==4 else x
    pred=issue.predict_antithetic(x,args.sampling_seed,args.point_members) if args.point_antithetic else issue.sample(x,32,args.sampling_seed)
    np.save(args.output,pred.cpu().numpy())
