import argparse,torch
import adapt_train as t
from fit_biv import setup
from fit_state import device
from radius_update import RadiusUpdate
from fit_credit import wrapped
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--arms',nargs='+',default=['radius','radius_noadapt','radius_blind','radius_h']);ap.add_argument('--seeds',nargs='+',type=int,default=[42]);ap.add_argument('--steps',type=int,default=1800);ap.add_argument('--long',action='store_true');a=ap.parse_args();device();orig=t.TMP;setup()
    tr=t.prepare('fit');va=t.prepare('source_selection')
    for role,d in [('fit',tr),('source_selection',va)]:d['credit']=torch.load(orig/role/'anchor_support.pt',map_location='cuda')
    t.get=wrapped;t.Calibrator=RadiusUpdate
    for s in a.seeds:
        for arm in a.arms:t.fit(arm,s,a.steps,tr,va,'_biv_long' if a.long else '_biv')
