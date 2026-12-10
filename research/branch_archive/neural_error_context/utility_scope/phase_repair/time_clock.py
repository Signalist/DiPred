"""A monotone, component-specific continuous issue-time coordinate, learned from the same fields."""
from phase_net import PhaseRepair
import torch


def resample_time(x, center, shift):
    n,c,t,h,w=center.shape
    tape=torch.cat((x[:,:,-1:],center),2)
    ref=torch.arange(1,t+1,device=x.device).view(1,1,t,1,1)
    clock=(ref+shift).clamp(0,t)
    lo=clock.floor().long()
    frac=clock-lo
    return tape.gather(2,lo)*(1-frac)+tape.gather(2,(lo+1).clamp_max(t))*frac


class TimeRepair(PhaseRepair):
    def __init__(self, arm):
        super().__init__('direct')
        self.history_only=arm=='time_history'

    def forward(self,x,fields,center,details=False):
        if self.history_only:
            fields=fields[:,:,[0,1,2,3,3,2,1]]
        _,add,_,path=super().forward(x,fields,center,True)
        time_change=resample_time(x,center,path)-center
        pred=center+add+time_change
        return (pred,add,time_change,path) if details else pred
