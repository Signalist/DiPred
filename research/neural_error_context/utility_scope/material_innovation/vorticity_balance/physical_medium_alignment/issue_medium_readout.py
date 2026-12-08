"""Issue a physical-band experiment from observed velocities and one frozen DiPred trajectory."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from density_model import prepare
from fit_dictionary import packet
from fit_medium_coverage import ARMS, OUT, STEPS, PhysicalReadout, make_inputs
from fit_pairs import AUX, auxiliary
from fit_horizon_state import verify
from issue_conditioned import ContextIssuer
from issue_prospective_band import TIMES
from scale_readout import predict
from train_prefix import configure


class MediumReadout(ContextIssuer):
    def __init__(self, fold, seed, arm, step, dx, dy):
        super().__init__(fold,('expert_aligned',))
        run=OUT/str(seed)
        proof=verify(run)
        folder=run/str(fold)/arm
        assert proof['fits'][f'{fold}/{arm}']==sha_file(folder/'receipt.json')
        record=verify(folder)
        weights=folder/f'step{step}.pt'
        assert record['products'][weights.name]==sha_file(weights)
        self.model=PhysicalReadout().cuda().eval()
        self.model.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True))
        self.aux=auxiliary(fold,verify(AUX))
        self.arm,self.dx,self.dy=arm,dx,dy

    @torch.inference_mode()
    def field(self, panel, stage):
        x=panel.data['x']
        meta=panel.data['rows'].assign(dx_m=self.dx,dy_m=self.dy)
        legal=self.prepare_fields(panel,stage)
        standard=tuple(x.new_tensor(self.standard[k]) for k in ('center','scale'))
        current,p=packet(legal,standard,None,self.context_heads['expert_aligned'])
        known=prepare(current,p,x,self.aux).pair
        data=make_inputs(x,p,panel.data['refs']['native'],meta,known)
        return predict(self.model,data,self.arm)[0].cpu()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--fold',type=int,choices=(0,1,2),default=0)
    p.add_argument('--rate',type=int,choices=(1,2),required=True)
    p.add_argument('--seed',type=int,choices=(42,7,109),default=42)
    p.add_argument('--arm',choices=ARMS,default='mixed_signed')
    p.add_argument('--step',type=int,choices=STEPS,default=240)
    p.add_argument('--dx',type=float,required=True,help='Effective horizontal spacing in metres on the 64-column issued grid.')
    p.add_argument('--dy',type=float,required=True,help='Effective vertical spacing in metres on the 32-row issued grid.')
    args=p.parse_args()
    array=np.load(args.input,allow_pickle=False)
    if array.shape!=(2,20,32,64) or not np.isfinite(array).all():
        p.error('Expected a finite observed velocity history with shape (2,20,32,64).')
    if args.output.exists() or not np.isfinite([args.dx,args.dy]).all() or min(args.dx,args.dy)<=0:
        p.error('Supply an unused output path and finite positive physical grid spacings.')
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    model=MediumReadout(args.fold,args.seed,args.arm,args.step,args.dx,args.dy)
    x=torch.as_tensor(array,dtype=torch.float32,device='cuda').unsqueeze(0)
    result=model.correct(x,args.rate,*model.single_issue(x,args.rate))
    issued=model.engine.spatial.engine
    assert issued.steps==TIMES and issued.reference.denoises==4
    assert result.shape==x.shape and result.isfinite().all()
    with args.output.open('xb') as handle:
        np.save(handle,result[0].numpy(),allow_pickle=False)


if __name__=='__main__':
    main()
