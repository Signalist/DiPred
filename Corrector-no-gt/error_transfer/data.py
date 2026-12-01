"""Measured prefixes on original source splits, with fresh tensors per scored episode."""
from pathlib import Path
import json
import h5py
import numpy as np
import torch
from flow import RAW, records
from complement import data as forced

ROOT=Path(__file__).resolve().parent
CACHE=ROOT.parent/'.cache/error-transfer'


class Episodes:
    def __init__(self,domain,role):
        self.domain=domain
        if domain=='dipred':
            if role=='test':
                from flow import PROTOCOL
                self.rows=json.loads(PROTOCOL.read_text())['records']['test']
            else:self.rows=records({'fit':'train','dev':'development'}[role])
        else:self.rows=forced.records('forced_'+role)
        self.arrays={}
        for r in self.rows:
            if domain=='dipred':
                with h5py.File(RAW/r['file'],'r') as f:
                    self.arrays[r['file']]=np.stack([f[k][:,::2,::2] for k in ('u','v')]).astype('f4')
            else:self.arrays[r['file']]=np.load(forced.storage(r),mmap_mode='r')

    def cases(self,H,role,seed=42):
        result=[]
        for r in self.rows:
            n=self.arrays[r['file']].shape[1]
            if n<20+H:continue
            if role=='fit':
                # Jitter stratified training origins independently of any forecast or target error.
                rng=np.random.default_rng(seed+sum(map(ord,r['file'])))
                count=6 if self.domain=='forced' else 4
                edges=np.linspace(0,n-20-H+1,count+1,dtype=int)
                starts=[int(rng.integers(a,max(a+1,b))) for a,b in zip(edges,edges[1:])]
            elif self.domain=='forced': starts=[0,min(2770,n-H-20)]
            else: starts=[s for s in (0,400) if s+20+H<=n]
            for start in sorted(set(starts)):
                result.append(dict(r,start=start))
        return result

    def load(self,rows,H):
        return torch.as_tensor(np.stack([self.arrays[r['file']][:,r['start']:r['start']+20+H] for r in rows]),device='cuda')


def groups(rows,n):
    for i in range(0,len(rows),n):yield rows[i:i+n]
