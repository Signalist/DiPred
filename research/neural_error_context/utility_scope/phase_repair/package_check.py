"""Verify measured fields, budgets, file pairing, immutable checksums and 5:2 plot geometry."""
from pathlib import Path
import json
import pandas as pd
from PIL import Image
from local_data import HERE,SOURCE,ROLES,digest


def main():
    lock=json.loads((HERE/'freeze_900.json').read_text())
    for fn,expected in lock['implementation'].items():
        assert digest(HERE/fn)==expected
    for arm,info in lock['heads'].items():
        assert digest(HERE/info['weights'])==info['sha256']
    regs=[json.loads(f.read_text()) for f in HERE.glob('*_receipt.json')]
    assert len(regs)==16 and len({(r['arm'],r['seed'],r['budget']) for r in regs})==16
    for r in regs:
        tag=f"{r['arm']}_{r['seed']}_{r['budget']}"
        assert digest(HERE/(tag+'.pt'))==r['sha']
        curve=pd.read_csv(HERE/(tag+'_curve.csv'))
        assert curve.step.tolist()==list(range(r['budget']+1))
        assert curve.loc[curve.criterion.idxmin(),'step']==r['selected']
        frame=pd.read_csv(HERE/(tag+'_leads.csv.gz'));assert len(frame)==372*20
        assert 'band' in frame and 'native' not in frame
        g=frame.groupby(['role','domain','file','origin','rate']).lead
        assert (g.nunique()==20).all() and (g.size()==20).all()
        assert r['params']==28660
    audit=json.loads((HERE/'issue_audit.json').read_text())
    assert all(r['backbone_labels']==([99,66,33,0] if k!='time_history' else []) for k,r in audit['checks'].items())
    d=pd.read_csv(HERE/'native_leads.csv.gz')
    assert len(d)==372*20 and d.groupby(['role','domain','file']).ngroups==63
    compare=pd.read_csv(HERE/'confirmation.csv')
    assert {'criterion','source_selection','sim_validation','valid'} == set(compare.role)
    plots=sorted(HERE.glob('*_mse.png'))+sorted(HERE.glob('*_gain.png'))
    assert len(plots)==14
    for p in plots:
        with Image.open(p) as im:
            assert im.width*2==im.height*5
    out=dict(trained_heads=len(regs),updates=sum(r['budget'] for r in regs),
        discarded_updates_failed_symmetric_e0=1,source_raw_leads_all_heads=sum(372*20 for r in regs),
        supervised_presentations=sum(r['train_presentations'] for r in regs),roles={
        k:json.loads((SOURCE/(k+'_identity.json')).read_text())['windows'] for k in ROLES},
        validation_files=63,source_images_5_to_2=len(plots))
    (HERE/'verified.json').write_text(json.dumps(out,indent=2)+'\n')

if __name__=='__main__':
    main()
