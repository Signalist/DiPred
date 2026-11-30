"""Freeze the complete scoring recipe, then open the historical test cohort for final scoring."""
import argparse
import datetime
import json
import torch

from distribution import MEMBERS,score_distribution
from flow import CHECKPOINT,PROTOCOL,ROOT,SOURCE,RESULTS,Native,sha
from score import score

LOCK=RESULTS/'final_freeze.json'
POINT=['native','oldA','oldG','frame','nnfree','analogmean','analogdiagonal','analogmiddle',
       'analogsplit','equilibrium','bridgeon','bridgeoff','bridgeperm']
DISTR=['native','analogsplit','rescenter','resordered','resperm','bridgeon','bridgeoff','bridgeperm']


def recipe():
    files=[CHECKPOINT,PROTOCOL,SOURCE/'reliability/backbone.py',SOURCE/'reliability/networks.py',
           SOURCE/'research/corrector_consistency/model.py',SOURCE/'results/corrector_consistency/config.json']
    files += [SOURCE/'results/corrector_consistency/checkpoints'/f'{k}_1000.pt' for k in ('A','G')]
    files += [ROOT/(m+'.py') for m in ['flow','correct','atlas','reduced','analog','neural','score','equilibrium',
                                       'motion_bank','bridge','distribution','final_score','predict']]
    files += [ROOT/'models'/m for m in ['flow_templates.pt','boundary_gain.pt','motion_bank.pt','motion_center.pt',
                                        'bridge_center.pt','equilibrium.pt']]
    files += [ROOT/'models'/f'{a}_s20_seed42_r1.pt' for a in ['frame','nnfree','analogmean','analogmiddle']]
    files += [ROOT/'models'/f'{a}_s{s}_seed{k}_r1.pt' for a in ['analogdiagonal','analogsplit']
              for s,k in [(5,42),(10,42),(20,42),(20,7),(20,109)]]
    return dict(starts=[400,40],horizon=400,primary_horizon=200,tail=40,physical_stride=1,
                point=POINT,distribution=DISTR,draw_seeds=MEMBERS,main_seed=42,alternate_seeds=[7,109],
                primary_point='analogsplit',primary_path='bridgeon',paired_controls=['analogdiagonal','bridgeoff','bridgeperm'],
                short_stride_methods=['native','analogsplit','analogdiagonal'],short_strides=[5,10],
                protocol='Forecasts see only initial twenty frames. Historical test labels are used only by frozen scores.',
                scope='Exploratory method development on the 12 development files. Historical test cohort has a prior research-use history.',
                endpoints='trajectory-mean physical MSE at 1-200, 161-200, 1-400, 361-400; temporal variogram lags 1,5,10; block-boundary jump MSE; ensemble energy score, CRPS, and within-block variance.',
                files={str(p):sha(p) for p in files})


def freeze():
    if LOCK.exists():
        raise FileExistsError(LOCK)
    r=recipe()
    r['utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    LOCK.write_text(json.dumps(r,indent=2)+'\n')
    print('frozen',sha(LOCK),flush=True)


def run():
    r=json.loads(LOCK.read_text())
    r.pop('utc')
    assert r==json.loads(json.dumps(recipe())), 'Frozen recipe or artifact changed.'
    native=Native()
    starts=r['starts']
    rows=[dict(row,start=s) for s in starts for row in json.loads(PROTOCOL.read_text())['records']['test']]
    assert len(rows)==24 and all(row['start']+420<=row['frames'] for row in rows)
    for arm in r['point']:
        score(arm,20,42,native,starts,'test',rows)
    for seed in r['alternate_seeds']:
        for arm in ['analogsplit','analogdiagonal']:
            score(arm,20,seed,native,starts,'test',rows)
    for stride in r['short_strides']:
        for arm in r['short_stride_methods']:
            score(arm,stride,42,native,starts,'test',rows)
    score_distribution('test',rows,starts,r['distribution'])
    (RESULTS/'test_completion.json').write_text(json.dumps(dict(freeze_sha256=sha(LOCK),conditions=len(rows),
                test_files=sorted(set(v['file'] for v in rows)),finished=datetime.datetime.now(datetime.timezone.utc).isoformat()),indent=2)+'\n')


if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('mode',choices=['freeze','score'])
    args=a.parse_args()
    with torch.no_grad():
        (freeze if args.mode=='freeze' else run)()
