"""Account for shared fits once and retain raw command logs and measured stage totals."""
from datetime import datetime,timezone
import shutil
from .common import *

def collect(begin,finish):
    fmt=lambda s:datetime.fromisoformat(s.replace('Z','+00:00'))
    total=dict(begin_utc=begin,latest_experimental_check_utc=finish,elapsed_minutes=(fmt(finish)-fmt(begin)).total_seconds()/60,
               budget_minutes=150,gpu_name=torch.cuda.get_device_name(0))
    # The five A state heads share a seed-specific pass. Their fit timers are cumulative.
    fits=[]
    for p in sorted((RESULTS/'weights').glob('*/*/*/fit.json')):
        task,name,seed=p.parts[-4:-1];a=load(p)
        fits.append(dict(task=task,name=name,seed=int(seed),seconds=a['seconds'],peak_mib=a['peak_mib'],updates=a['updates']))
    f=pd.DataFrame(fits);anchor=f[f.name.str.startswith('fit_')];state=f[f.name.str.startswith('state_')];b=f[f.task=='B']
    total['offline_seconds']={'A_matched_retraining':float(anchor.seconds.sum()),'A_state_shared_across_decoders':float(state.groupby('seed').seconds.max().sum()),
                             'B_calibration_and_learning':float(b.seconds.sum())}
    total['fit_counts']={'A_anchor':len(anchor),'A_state':len(state),'B':len(b)}
    total['peak_fit_mib']=float(f.peak_mib.max())
    per=[]
    for panel in ('development','outer','numerical'):
        for t in 'AB':
            p=RESULTS/panel/t/('evaluation-costs.csv' if panel=='development' else 'cost.csv')
            c=pd.read_csv(p)
            per.append(dict(panel=panel,task=t,blocks=int(c.blocks.sum()),native_calls=int(c.native_calls.sum()),verified_cache=int(c.cached.sum()),
                   summed_run_seconds=float(c.seconds.sum()),issue_seconds=float(c.issue_seconds.sum()),reveal_seconds=float(c.reveal_seconds.sum()),peak_mib=float(c.peak_mib.max())))
    total['evaluation']=per
    live=pd.read_csv(RESULTS/'live-costs.csv');total['live_api_cost_rows']=len(live)
    save(RESULTS/'resource-accounting.json',total)
    folder=RESULTS/'execution';folder.mkdir(exist_ok=True)
    for p in sorted(CACHE.glob('*.log')):
        if p.name not in ('release.log','package.log'):shutil.copyfile(p,folder/p.name)
if __name__=='__main__':
    import sys
    collect(*sys.argv[1:])
