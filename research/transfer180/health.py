"""Test physical dual-state equivalence and sensitivity at every window of the sealed panel."""
import numpy as np
import pandas as pd
from .separate import *

@torch.no_grad()
def audit():
    setup(42);obs=Observations(episodes('train')[0]);native=Native()
    eye=PhysicalHeads(42,dict(mode='dual'));separate=PhysicalSession('A',native,eye)
    joint=Session('A',native,Closed(42),True)
    for m in (separate,joint):m.reset(obs.h,.02)
    archived=[]
    for k in range(9):
        b,z=separate.predict_block();bb,zz=joint.predict_block()
        assert torch.equal(b,bb) and torch.equal(z,zz) and torch.equal(separate.h,joint.h)
        signature=sha(host(z).tobytes());archived.append((z,signature))
        try:separate.reveal(obs.h,last_frame=40+20*k,observed_through=(39+20*k)*.02)
        except RuntimeError:pass
        else:raise AssertionError('unexpected truth')
    assert all(sha(host(z).tobytes())==a for z,a in archived)
    # The two heads can alter the public field and the actual next input independently.
    separate.reset(obs.h,.02);eye.coef[1,:,:,0].fill_(.2)
    b,z=separate.predict_block();assert torch.equal(z,archived[0][0]) and not torch.equal(separate.h,z)
    expected=native(separate.h);next_b,_=separate.predict_block();assert torch.equal(next_b,expected)
    save(RESULTS/'head-audit.json',dict(tied_matches_closed=9,rejects_reveal=True,archive_immutable=True,
         changing_only_state_head_preserves_current_issue=True,next_native_reads_physical_state=True))

@torch.no_grad()
def sensitivity():
    lock=load(HERE/'protocol/deploy.json')['A'];rows=[];state_tables=[]
    names=['native']+[n for n,v in lock['arms'].items() if v['spec']['family']=='separate']
    for n in names:
        entry=lock['arms'][n]
        for seed in SEEDS:
            setup(seed);nat=Native();loc=CACHE/'outer/A'/n/str(seed)
            fields=np.memmap(loc/'fields.f32','f4','r').reshape(-1,9,2,2,20,32,64)
            if n=='native':
                net,_=build('A',entry['spec'],seed);s=Session('A',nat,net,True)
                states=fields[:,:,1]
            else:
                ck=HERE/entry['checkpoints'][str(seed)]['path']
                s=PhysicalSession('A',nat,PhysicalHeads(seed,entry['spec'],ck))
                states=np.memmap(loc/'states.f32','f4','r').reshape(-1,9,2,20,32,64)
                state_tables.append(pd.read_csv(loc/'state.csv.gz').assign(arm=n,seed=seed))
            for i,r in enumerate(episodes('outer')):
                obs=Observations(r);gen=torch.Generator(device='cuda').manual_seed(82000+i)
                noise=torch.randn(obs.h.shape,generator=gen,device='cuda')
                perturbed=obs.h+1e-5*obs.h.square().mean().sqrt()*noise/noise.square().mean().sqrt()
                initial=(perturbed-obs.h).double().square().mean().sqrt().item()
                s.reset(perturbed,r['dt'],r['issue_time']-19*r['dt'])
                for k in range(9):
                    _,z=s.predict_block();dz=host(z)[0].astype('d')-fields[i,k,1]
                    dh=host(s.h)[0].astype('d')-states[i,k]
                    rows.append(dict(arm=n,seed=seed,domain=r['domain'],file=r['file'],start=r['start'],k=k,
                                input_rms=initial,state_rms_ratio=np.sqrt(np.mean(dh**2))/initial,
                                issued_rms_ratio=np.sqrt(np.mean(dz**2))/initial))
    pd.concat(state_tables).to_csv(RESULTS/'A/physical-states.csv.gz',index=False)
    pd.DataFrame(rows).to_csv(RESULTS/'A/sensitivity.csv.gz',index=False)

if __name__=='__main__':audit() if sys.argv[1]=='audit' else sensitivity()
