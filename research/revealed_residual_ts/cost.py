"""Time a single operational stream on real known inputs and measure adaptation separately."""
import random
import time
import pandas as pd
import torch
from .data import OUT,Native,configure,json,records,tape
from .stream import Stream

def timed(call):
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    before=torch.cuda.memory_allocated();start=time.perf_counter()
    result=call();torch.cuda.synchronize()
    return result,(1000*(time.perf_counter()-start),torch.cuda.max_memory_allocated()-before,torch.cuda.max_memory_allocated())

def main():
    configure();z=tape('selection',records('selection')[0]);w=z['w'][:12].cuda()
    lock=json.loads((OUT/'fixed-lock.json').read_text());opt=json.loads((OUT/'online-lock.json').read_text())['options']
    n=Native();rows=[]
    configs=[(k,k,1,0.,(0,0,1)) for k in ('raw','b1','none','mean','equiv','direct')]
    configs += [(label,'ts',count,gain,(0,0,1)) for label,count,gain in [('ts1',1,0.),('ts4',4,0.),('ts',lock['draws'],0.),
                   ('guided',lock['draws'],lock['gain']),('positive',lock['draws'],lock['positive_gain'])]]
    configs += [(k+'_online',k,lock['draws'] if k=='ts' else 1,0.,opt[k]['positive']) for k in opt]
    # Interleave methods across repetitions so a burst of external GPU traffic
    # does not coincide with every measurement of one method.
    for repeat in range(7):
        order=configs.copy()
        random.Random(2111+repeat).shuffle(order)
        for label,k,count,gain,online in order:
            stream,reset=timed(lambda:Stream(w[:1],'cost',k,42,lock['steps'],count,gain,online,native=n))
            head=stream.model
            counter={'base':0,'readout':0}
            def hook(key):
                def count_call(*unused):counter[key]+=1
                return count_call
            if head is not None:
                head.base.register_forward_pre_hook(hook('base'))
                if k!='b1':head.net.register_forward_pre_hook(hook('readout'))
            j=3+repeat
            for warm in range(j):
                stream.predict()
                stream.reveal(w[warm+1:warm+2])
            counter.update(base=0,readout=0)
            calls=n.calls
            issued,inf=timed(stream.predict)
            pred_calls=counter.copy()
            _,upd=timed(lambda:stream.reveal(w[j+1:j+2]))
            rows.append(dict(method=label,repeat=j-2,pred_ms=inf[0],pred_extra_bytes=inf[1],pred_peak_bytes=inf[2],
                reveal_ms=upd[0],reveal_extra_bytes=upd[1],reveal_peak_bytes=upd[2],native_calls=n.calls-calls,
                native_params=sum(v.numel() for v in n.parameters()),corrector_params=sum(v.numel() for v in head.parameters()) if head else 0,
                online_params=sum(v.numel() for v in head.net.future.parameters()) if online[0] else 0,
                reset_ms=reset[0],reset_extra_bytes=reset[1],base_forward_calls=pred_calls['base'],
                readout_forward_calls=pred_calls['readout'],update_readout_calls=counter['readout']-pred_calls['readout'],
                sample_step_evaluations=count*lock['steps'] if k=='ts' else 0,
                guidance_grad_batches=lock['steps']-1 if gain else 0,
                device=torch.cuda.get_device_name()))
            del stream,head,issued,_
    pd.DataFrame(rows).to_csv(OUT/'operational-cost.csv',index=False)
    stages=[]
    for path in sorted(OUT.glob('train-*.csv')):
        _,kind,seed=path.stem.split('-');q=pd.read_csv(path)
        stages.append(dict(method=kind,seed=int(seed),updates=int(q.step.max()),window_exposures=int(q.step.max())*12,
                           validations=len(q),seconds=q.seconds.max(),peak_bytes=q.peak_bytes.max(),readout_params=q.parameters.max()))
    pd.DataFrame(stages).to_csv(OUT/'offline-cost.csv',index=False)
if __name__=='__main__':main()
