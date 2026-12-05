"""Carry out the registered source advancement comparison prior to evaluating opened domains."""
import argparse
import json
import math
import sys
import subprocess
from lock_child import weight
from anchored_risk import AnchoredRisk
from train_phase import HERE,torch,batch,device,phase_val,donor_index

def decision(advance):
    device();va=batch('source_selection');ref=AnchoredRisk('anchor_patch').cuda().eval();ref.load_state_dict(torch.load(HERE/'anchor_patch_42.pt')['weights'])
    control=phase_val(ref,va,donor_index(va[3],va[0]));models={a+'_42':weight(a,42) for a in ('phase','phase_blind')}
    def criterion(arm):
        n,s,j,p=models[arm+'_42']['metrics'];return (n>1.04,.4*math.log(n)+.2*(math.log(s)+math.log(j)+math.log(p)))
    choice=min(['phase','phase_blind'],key=criterion);n,s,j,p=models[choice+'_42']['metrics'];go=n<=1.04 and p<=.95*control
    proposal=dict(source_selected=choice,anchor_patch_phase=control,advance=go,models=models)
    lock=HERE/'phase_decision.json'
    if lock.exists() and json.loads(lock.read_text())!=proposal:raise ValueError('source decision changed')
    lock.write_text(json.dumps(proposal,indent=2)+'\n');print(proposal,flush=True)
    if advance and go:
        subprocess.run([sys.executable,str(HERE/'train_phase.py'),'--arms',choice,'--seeds','43','44'],check=True)
    if go:
        for seed in (43,44):models[choice+'_'+str(seed)]=weight(choice,seed)
    final=json.loads((HERE/'anchor_issuance.json').read_text());final['source_selected']=choice;final['models'].update(models)
    path=HERE/'phase_issuance.json'
    if path.exists() and json.loads(path.read_text())!=final:raise ValueError('issuance changed')
    path.write_text(json.dumps(final,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--advance',action='store_true');decision(p.parse_args().advance)
