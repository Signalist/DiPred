"""Allocate the native gate's entire capacity to a legitimate history direction in the X-only control."""
from shadow_net import Shadow
from shadow_data import HERE,ROLES,weights,device,get
from train_shadow import train

class ActiveHistory(Shadow):
    def __init__(self,arm):
        if arm!='history_active':raise ValueError(arm)
        super().__init__('adapt')
    def forward(self,x,b,ff8,ff12,ff20,details=False):
        surrogate=x[:,:,-1:].expand_as(ff20)
        return super().forward(x,surrogate,ff8,ff12,ff20,details)

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--strong',action='store_true');a=ap.parse_args();device();data={}
    if a.strong:
        from strong_anchor import load
    else:load=get
    for r in ROLES:
        o=load(r);data[r]=({k:v.cuda() for k,v in o['arrays'].items()},o['rows'],weights(o['rows']))
    train('history_active',42,900,data,folder=HERE/('strong' if a.strong else '.'),model_class=ActiveHistory)
