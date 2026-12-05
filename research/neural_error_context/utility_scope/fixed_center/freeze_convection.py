"""Bind unchanged old predictors, nine new residual heads and an independently refitted history arm."""
import json
import sys
from pathlib import Path
from issue_fixed import HERE,ROOT
from panel_data import REPO,unique_write,verified
from state_data import file_hash
from cohorts.rayleigh.rb_panel import bind
def main():
    paths=set();hashes={}
    for ph in ('confirmation','replication'):
        verified(ph);f=ROOT/'cohorts'/('well_'+ph+'_freeze.json')
        hashes.update(json.loads(f.read_text())['files']);paths.add(f)
    ext=ROOT/'external_dependency_lock.json'
    for p,h in json.loads(ext.read_text()).items():
        if file_hash(REPO/p)!=h:raise ValueError(p)
        hashes[p]=h
    paths.update(ROOT/'fixed_history'/name for name in ('core.py','affine_matched_42_1200.pt','signed_42_1200.pt','signed_7_1200.pt','signed_109_1200.pt','fit_history.py','PROTOCOL.md'))
    paths.update(HERE.glob('*.pt'))
    paths.update(HERE/name for name in ('train_fixed.py','issue_fixed.py','convection.py','freeze_convection.py','PROTOCOL.md'))
    paths.update(ROOT/'cohorts/rayleigh'/n for n in ('rb_panel.py','reservation.json','register_metadata.py'))
    for path in paths:hashes[str(path.relative_to(REPO))]=file_hash(path)
    assert len(list(HERE.glob('*.pt')))==9
    spec=dict(primary='fixed_signed_42',denominator='matched_affine_1200',
              secondary=['fixed_raw_42','fixed_power_42','fixed_history_42','empirical','increment_ar','H','native','simple_refit'],
              unit='Complete 1-20 physical velocity MSE, equal files. Compare also per physical regime, mean and fluctuations, lag 1/4, and first/last 5. Report all seeds, all registered and frame overlap sensitivity. Different Ra in one simulation family. No target-dependent switching or rescaling.',
              interpretation='A lower loss than a frozen matched affine is a point correction. Independent signed mechanism separately requires lower loss than raw and power on repeated initializations; native value requires advantage over appropriately refitted pure history and other strong history and empirical competitors.',
              files=hashes)
    dst=HERE/'prospective_lock.json';unique_write(dst,spec)
    print(file_hash(dst),bind(dst),len(hashes),flush=True)
if __name__=='__main__':main()
