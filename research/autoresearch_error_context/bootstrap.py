"""Restore ignored project dependencies from pinned Git objects into the TS cache."""
import subprocess
import tarfile
from pathlib import Path
import json
import os

ROOT=Path(__file__).resolve().parent
base=Path(os.getenv('DIPRED_TS_ROOT',ROOT.parents[1])).resolve()
lock=json.loads((ROOT/'SOURCES.lock.json').read_text())
deps=base/'.cache/error-context-deps'
regional=base/'.cache/regional-law-checkout'
folders='residual_state_20x20 observed_wake_modes local_error_source signed_error_dynamics local_wave_crossings reference_error_states full_field_context residual_joint_law'.split()
def extract(ref,dst,files):
    dst.mkdir(parents=True,exist_ok=True)
    cmd=['git','-C',str(base),'archive',ref,*files]
    proc=subprocess.Popen(cmd,stdout=subprocess.PIPE)
    with tarfile.open(fileobj=proc.stdout,mode='r|') as ar:ar.extractall(dst)
    if proc.wait():raise RuntimeError(cmd)
ref=lock['history']['neural-error-context-v5']
for name in ('neural_error_context','residual_campaign','transferable_residuals','conditional_residual_transport'):
    if not (deps/'research'/name).is_dir():extract(ref,deps,['research/'+name])
if not (deps/'Corrector-no-gt/error_transfer/local_pulse_credit.py').exists():
    paths=subprocess.check_output(['git','-C',str(base),'ls-tree','-r','--name-only',ref,'Corrector-no-gt']).decode().splitlines()
    extract(ref,deps,[p for p in paths if p.endswith(('.sh','.py'))])
for name in folders:
    dst=deps/'research'/name
    if dst.exists():continue
    source=regional/'research'/name
    if not source.is_dir():extract(lock['history']['residual-joint-law'],regional,['research/'+name])
    dst.symlink_to(source,target_is_directory=True)
for key,name in [('autoresearch','autoresearch-upstream'),('scientist_v2','scientist-v2')]:
    repo=base/'.cache'/name
    if not repo.exists():subprocess.run(['git','clone',lock[key]['url'],str(repo)],check=True)
    subprocess.run(['git','-C',str(repo),'cat-file','-e',lock[key]['commit']+'^{commit}'],check=True)
