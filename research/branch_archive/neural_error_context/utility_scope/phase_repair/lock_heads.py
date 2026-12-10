"""Lock the four specified source heads before any facility scores are opened."""
import json
import pandas as pd
import torch
from local_data import HERE,SOURCE,digest,device
from issued import bundle
from spatial_cycle import center_net


def register():
    arms=('time','direct','time_history','warp')
    reg=dict(source_only=True,seed=42,budget=900,heads={},implementation={},centers={})
    for arm in arms:
        tag=arm+'_42_900'
        rec=json.loads((HERE/(tag+'_receipt.json')).read_text())
        reg['heads'][arm]=dict(weights=tag+'.pt',sha256=rec['sha'],step=rec['selected'],
                               trainables=rec['params'],center_sha256=rec['center_sha'])
    for source in ('phase_net.py','time_clock.py','frozen_heads.py'):
        reg['implementation'][source]=digest(HERE/source)
    for name in ('expanded_affine_42_1200.pt','expanded_hist_affine_42_1200.pt'):
        reg['centers'][name]=digest(SOURCE/name)
    reg['source_manifest_sha256']=rec['source_ids']
    path=HERE/'freeze_900.json'
    if path.exists():
        assert json.loads(path.read_text())==reg
    else:
        path.write_text(json.dumps(reg,indent=2)+'\n')


@torch.inference_mode()
def check():
    from frozen_heads import FrozenHeads
    device()
    x,z,y=[v[:2].cuda() for v in bundle('source_selection')['data']]
    p=FrozenHeads().from_centers(x,z,center_net('signed')(x,z),center_net('history')(x,z))
    report={}
    for arm,out in p.items():
        observed=(out-y).square().mean((1,3,4)).cpu()
        ref=pd.read_csv(HERE/(arm+'_42_900_leads.csv.gz')).mse.iloc[:40].to_numpy().reshape(2,20)
        e=(observed-torch.from_numpy(ref)).abs().max().item()
        assert e<1e-8
        report[arm]=dict(max_versus_per_lead=e,first_two_window_mse=observed.mean(1).tolist())
    path=HERE/'freeze_900_audit.json'
    if path.exists():
        published=json.loads(path.read_text())
        for arm in report:
            assert abs(max(published[arm]['first_two_window_mse'])-max(report[arm]['first_two_window_mse']))<1.e-8
    else:
        path.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    register()
    check()
