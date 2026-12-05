"""Keep the true forecast target when reflecting the native-specific training direction."""
import argparse
import torch
from train_repair import cache,fit
def training_data(role,track,mode):
    honest=cache(role,track,mode)
    if role not in ('train','fit','sim_fit'):return honest
    flipped=cache(role,track,mode,flip=True)
    assert honest['rows']==flipped['rows'] and torch.equal(honest['parts'][-1],flipped['parts'][-1])
    return dict(rows=honest['rows']+flipped['rows'],parts=[torch.cat((a,b)) for a,b in zip(honest['parts'],flipped['parts'])],
                identity=[honest['identity'],flipped['identity']])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--arms',nargs='+',default=['signed','power','raw','library']);p.add_argument('--seeds',nargs='+',type=int,default=[42])
    a=p.parse_args();fit('expanded',a.arms,a.seeds,1200,training_data,'_signstress')
