"""Score the fixed seven-field controls with a separately registered affine extension."""
import argparse
import json
import torch
from affine_stack import Affine
from stack_heads import HEADS
from score_controls import lock,run,EXTERNAL
from seven_bank import HERE,ROLES
from fit_state import device
from state_data import file_hash

def config(replicate):
    heads={42:['activity','spatial','band','affine'],7:['spatial','band'],109:['spatial','band']}
    if replicate:
        for seed in (7,109):heads[seed].append('affine')
    return heads

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('roles',nargs='+',choices=ROLES+EXTERNAL);a.add_argument('--freeze',action='store_true');a.add_argument('--replicate-affine',action='store_true');o=a.parse_args()
    HEADS['affine']=Affine
    conf=config(o.replicate_affine)
    artifacts=lock(conf)
    for name in ['score_all.py','affine_stack.py','AFFINE_PROTOCOL.md']:artifacts[name]=file_hash(HERE/name)
    receipt=dict(config={str(k):v for k,v in conf.items()},artifacts=artifacts)
    file=HERE/'all_control_lock.json'
    if o.freeze:
        if any(r not in ROLES for r in o.roles):raise ValueError('Source-only freeze required')
        file.write_text(json.dumps(receipt,indent=2)+'\n')
    else:assert json.loads(file.read_text())==receipt
    device();torch.set_num_threads(1)
    for role in o.roles:run(role,conf)
