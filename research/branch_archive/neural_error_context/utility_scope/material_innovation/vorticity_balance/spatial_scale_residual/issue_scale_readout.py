"""Issue the trained scale corrector from one observed history and one Native call."""

import argparse
from pathlib import Path

import numpy as np
import torch

from acquire_poitiers import sha_file
from density_model import prepare
from fit_dictionary import packet
from fit_horizon_state import verify
from fit_pairs import AUX, auxiliary
from fit_scale_readout import OUT, ROOT, STEPS, restore
from issue_conditioned import ContextIssuer
from issue_forecast_stress import audit
from issue_prospective_band import TIMES
from run_innovations import read_json
from scale_readout import ARMS, inputs, predict
from train_prefix import configure

LEGAL = tuple(k for k in ARMS if k!='mismatched_native')


class ScaleIssuer(ContextIssuer):
    def __init__(self, fold, seed, arm, step):
        super().__init__(fold, ('expert_aligned',))
        run = OUT/str(seed)
        key = f'{fold}/{arm}'
        path = run/key
        receipt = read_json(path/'receipt.json')
        if (run/'receipt.json').is_file():
            assert sha_file(path/'receipt.json') == read_json(run/'receipt.json')['fits'][key]
        assert receipt['definition'] == sha_file(run/'definition.json')
        self.head = restore(path,step)
        self.arm = arm
        self.aux = auxiliary(fold,verify(AUX))
        self.forecast_weights.update(scale_fit=sha_file(path/'receipt.json'),scale_weights=sha_file(path/f'step{step}.pt'))

    @torch.inference_mode()
    def field(self, panel, stage):
        x = panel.data['x']
        rates = x.new_tensor(panel.data['rows'].rate.to_numpy())
        current = self.prepare_fields(panel, stage)
        standard = tuple(x.new_tensor(self.standard[k]) for k in ('center','scale'))
        query, point = packet(current, standard, None, self.context_heads['expert_aligned'])
        support = prepare(query,point,x,self.aux).pair
        readout = inputs(x,point,panel.data['refs']['native'],rates,support)
        return predict(self.head,readout,self.arm)[0].cpu()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold',type=int,choices=(0,1,2),default=0)
    parser.add_argument('--seed',type=int,choices=(42,7,109),default=42)
    parser.add_argument('--step',type=int,choices=STEPS,default=480)
    parser.add_argument('--arm',choices=LEGAL,default='native_signed')
    parser.add_argument('--input',type=Path)
    parser.add_argument('--output',type=Path)
    parser.add_argument('--rate',type=int,choices=(1,2))
    parser.add_argument('--audit',action='store_true')
    a = parser.parse_args()
    if not a.audit and (a.input is None or a.output is None or a.rate is None or a.output.exists()):
        parser.error('Supply one observed velocity history, cadence and an unused output path.')
    configure()
    torch.backends.cuda.matmul.allow_tf32 = False
    model = ScaleIssuer(a.fold,a.seed,a.arm,a.step)
    if a.audit:
        a.role='measured'
        audit(model,a,ROOT/'readout_online')
    else:
        sample = np.load(a.input,allow_pickle=False)
        if sample.shape != (2,20,32,64) or not np.isfinite(sample).all():
            parser.error('Expected finite physical velocities of shape (2,20,32,64).')
        x = torch.as_tensor(sample,dtype=torch.float32,device='cuda').unsqueeze(0)
        future = model.correct(x,a.rate,*model.single_issue(x,a.rate))
        live = model.engine.spatial.engine
        assert live.steps == TIMES and live.reference.denoises == 4
        with a.output.open('xb') as f:
            np.save(f,future[0].numpy(),allow_pickle=False)
