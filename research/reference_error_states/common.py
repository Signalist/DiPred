from pathlib import Path
import json
import os
import torch
import numpy as np
from fit_state import probability
from state_data import UNIT,file_hash
ROOT=Path(__file__).resolve().parent
CACHE=Path(os.getenv('DIPRED_REFERENCE_CACHE','/tmp/dipred-reference-error-states'))
ROLES=('fit','source_selection','development','historical')

def load(role):
    path=CACHE/(role+'.pt')
    expected=json.loads((ROOT/'inputs.json').read_text())[role]['cache']
    assert file_hash(path)==expected
    return torch.load(path,map_location='cpu')

def legal(x,b,v):
    m=x.mean(2,keepdim=True)
    return torch.cat([m.squeeze(2)/.1,((x-m)/UNIT).flatten(1,2),((v-m)/UNIT).flatten(1,2),((v-b)/UNIT).flatten(1,2)],1)

def states(e,threshold):
    return (e>=-threshold).long()+(e>threshold).long()

def first_positive(state):
    lead=torch.arange(1,21,device=state.device)[None,None,:,None,None]
    return torch.where(state==2,lead,21).min(2).values-1

def threshold():
    return torch.tensor(json.loads((ROOT/'scale.json').read_text())['threshold'],dtype=torch.float32,device='cuda')[None,:,None,None,None]
