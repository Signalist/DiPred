"""Independent source retrains for global timing and sign-insensitive symmetric interpolation."""
import argparse
import json
import torch
import train_phase as learner
from local_data import HERE, prepare, device, digest
from phase_net import PhaseRepair
from time_clock import resample_time


class ClockControl(PhaseRepair):
    def __init__(self,arm):
        super().__init__('direct')
        self.mode=arm

    def forward(self,x,fields,center,details=False):
        _,add,_,path=super().forward(x,fields,center,True)
        if self.mode=='global_time':
            query=path.mean((-2,-1),keepdim=True).expand_as(path)
            velocity=resample_time(x,center,query)
        elif self.mode=='symmetric_time':
            # Piecewise-linear symmetric interpolation expressed in the magnitude coordinate.
            # The forward derivative of that coordinate at zero is the discrete temporal curvature.
            mag=torch.where(path>=0,path,-path)
            low=mag.floor()
            frac=mag-low
            tape=torch.cat((x[:,:,-1:],center),2)
            t=center.shape[2]
            idx=torch.arange(1,t+1,device=x.device).view(1,1,t,1,1)
            def pair(k):
                minus=(idx-k).clamp(0,t).long()
                plus=(idx+k).clamp(0,t).long()
                return .5*(tape.gather(2,minus)+tape.gather(2,plus))
            velocity=pair(low)*(1-frac)+pair(low+1)*frac
        else:
            raise ValueError(self.mode)
        change=velocity-center
        pred=center+add+change
        return (pred,add,change,path) if details else pred


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--arms',nargs='+',choices=['global_time','symmetric_time'],default=['global_time','symmetric_time'])
    cfg=args.parse_args()
    device()
    ds=prepare(False)
    learner.PhaseRepair=ClockControl
    for arm in cfg.arms:
        learner.train(ds,arm,42,900)
        path=HERE/f'{arm}_42_900_receipt.json'
        rec=json.loads(path.read_text())
        rec['control_code']=digest(HERE/'clock_controls.py')
        rec['clock_code']=digest(HERE/'time_clock.py')
        path.write_text(json.dumps(rec,indent=2)+'\n')
