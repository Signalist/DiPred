"""Shared-GPU B=1 timing for source-frozen decoder inference, excluding DiPred."""
import time
import numpy as np
import pandas as pd
import torch
from decoder_eval import DecoderIssue
from decoder_probe import ROOT,prep,get
from fit_state import device,load_split

@torch.inference_mode()
def main():
    device();va=prep('source_selection');raw=load_split('source_selection');rows=[]
    for arm in ('x_only','x_internal','q','q_internal'):
        issue=DecoderIssue(arm,42)
        i=12;x,b,v,f=va['x'][i:i+1],va['b'][i:i+1],va['v'][i:i+1],raw['f'][i:i+1].cuda()
        args=get(va,[i],[i])
        for case,call in (('cached_head',lambda:issue.net(*args)),('from_issued_x_b_v_f',lambda:issue(x,b,v,f))):
            for _ in range(5):call()
            torch.cuda.synchronize()
            for rep in range(24):
                start=time.perf_counter();ans=call();torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
                rows.append(dict(arm=arm,stage=case,repeat=rep,ms=elapsed,trainable=sum(p.numel() for p in issue.net.parameters()),total_params_readout=sum(p.numel() for p in issue.net.parameters()),batch=1,additional_native_calls=0,head_nfe=1,device=torch.cuda.get_device_name(),files=1))
    d=pd.DataFrame(rows);d.to_csv(ROOT/'decoder_cost.csv',index=False);print(d.groupby(['arm','stage']).ms.median().to_string())
if __name__=='__main__':main()
