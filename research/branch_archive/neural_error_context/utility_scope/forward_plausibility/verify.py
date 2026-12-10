"""Verify protected source identities, every trained weight and actual 20-frame file records."""
import json
import pandas as pd
from PIL import Image
from plaus_data import HERE,TRAIN,VAL,sha
from action import ARMS


def main():
    sx=json.loads((HERE/'source_split.json').read_text())
    for r in TRAIN:
        assert not set(sx['direction/'+r]['files'])&set(sx['calibration/'+r]['files'])
    receipts=[json.loads(p.read_text()) for p in HERE.glob('*_receipt.json')]
    assert len(receipts)==14
    for p in HERE.glob('*_receipt.json'):
        k=p.name[:-len('_receipt.json')];r=json.loads(p.read_text());fp=HERE/(k+'.pt')
        assert sha(fp)==r.get('sha',r.get('head_sha'))
        curve=pd.read_csv(HERE/(k+'_train.csv'))
        assert list(curve.step)==list(range(1,r['steps']+1)) and curve.grad.notna().all()
        assert r['source_split_sha']==sha(HERE/'source_split.json')
    d=pd.read_csv(HERE/'physical_leads.csv.gz')
    expected={*ARMS,'direct_plain','center','fforma','native'}
    assert set(d.arm)==expected and set(d.role)==set(VAL)
    ix=['role','domain','file','origin','rate','arm']
    assert d.groupby(ix).lead.nunique().eq(20).all() and d.groupby(ix).size().eq(20).all()
    assert len(d)==len(expected)*372*20
    pics=sorted(HERE.glob('*_gain.png'))+sorted(HERE.glob('*_mse.png'))
    assert len(pics)==14
    for pic in pics:
        with Image.open(pic) as im:assert im.width*2==im.height*5
    audit=json.loads((HERE/'issue_audit.json').read_text());assert all(v['stages']==[99,66,33,0] for v in audit.values())
    assert all(v['nested_inference_difference']==0 for v in audit.values())
    nums=json.loads((HERE/'numeric.json').read_text())
    assert nums['relative_direction_error']<.07 and nums['power_match_relative']<1e-6
    groups=d.groupby(['role','domain','file']).ngroups
    out=dict(direction_models=4,coefficient_models=len(ARMS),total_gradient_updates=sum(r['steps'] for r in receipts),
        supervised_window_presentations=sum(r['samples'] for r in receipts),validation_files=groups,
        validation_windows=372,model_lead_records=len(d),source_plots_5_to_2=len(pics),gradient_audit=nums['relative_direction_error'],
        max_cache_live=max(r['live_vs_cached_max'] for r in audit.values()))
    (HERE/'verified.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':main()
