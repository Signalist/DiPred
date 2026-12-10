"""Warm CUDA timings for individual query reductions and whole conditional sampling."""
import csv
import time
import numpy as np
from budget_lib import HERE,torch,restored,draw
from budget_scores import generator
from common import load
from fit_state import device
from queries import BOXES,box,query
from law import Law
def time_repeat(func,inner=10):
    for _ in range(3):
        func()
    torch.cuda.synchronize()
    values=[]
    for _ in range(12):
        begin=time.perf_counter()
        for _ in range(inner):
            func()
        torch.cuda.synchronize()
        values.append((time.perf_counter()-begin)*1000/inner)
    return values
@torch.inference_mode()
def main():
    device()
    z=load('source_selection')['z'][:1].cuda()
    prior=Law('separable');s=prior.scale(z)
    e0=prior.sample(s,32,generator(533))
    rows=[]
    def bench(name,f,inner):
        for i,t in enumerate(time_repeat(f,inner)):
            rows.append(dict(task=name,repeat=i,ms_per_window=t,members=32))
    for w in (32,48,72):
        net=restored('correlated',w,'full',4800)
        bench(f'flow_w{w}_nfe4_no_prior_or_backbone',lambda:draw(net,z,s,e0,4),4)
    draws=draw(net,z,s,e0,4)
    m=lambda i:box(draws,BOXES[i]).mean((-1,-2,-3))
    fs=[lambda:m(0),lambda:m(1),lambda:m(2),lambda:m(3)-m(0),lambda:m(4)-m(5),
        lambda:box(draws,BOXES[6]).abs().amax((-1,-2,-3)),lambda:query(draws)]
    for tag,f in zip(['Q1','Q2','Q3','Q4','Q5','Q6','all_six'],fs):
        bench(tag,f,64)
    bench('conditional_prior_sampling_given_s',lambda:prior.sample(s,32,generator(8)),8)
    bench('frozen_scale_given_z',lambda:prior.scale(z),8)
    with (HERE/'budget_timing.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()
