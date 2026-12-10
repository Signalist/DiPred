"""Collect and verify runtime model weights before opening either new shear panel."""
import json
import os
import sys
from pathlib import Path
import torch
from score_panel import ROOT,Suite,PROTOCOL
from panel_data import freeze,unique_write,verified,REPO
from fit_state import device,restored,WEIGHTS
from state_data import CHECKPOINT,file_hash,Native,LinearStageRelease,load_one
from seven_bank import weights_paths
from score_panel import __file__ as scorer

def build():
    device()
    paths=set()
    load=torch.load
    def audit(path,*args,**kwargs):
        if isinstance(path,(str,os.PathLike)):paths.add(Path(path).resolve())
        return load(path,*args,**kwargs)
    torch.load=audit
    try:
        suite=Suite()
        native=Native()
        direct=restored('direct_long',42)
        simple=load_one('simple',42)
        release=LinearStageRelease()
    finally:torch.load=load
    v5=ROOT.parent
    paths.update(p.resolve() for p in [*weights_paths(),CHECKPOINT,WEIGHTS/'normalization.pt',Path(scorer),Path(__file__)])
    for name in ('dynamics','controls'):
        folder=ROOT/name
        paths.update(p.resolve() for p in folder.glob('*.py'))
    for name in ('utility_weights.json','PROTOCOL.md'):paths.add(ROOT/'dynamics'/name)
    for name in ('all_control_lock.json','matched_lock.json'):
        paths.add(ROOT/'controls'/name)
    paths.update((v5/p).resolve() for p in json.loads((v5/'freeze_confirmation.json').read_text())['files']
                 if (v5/p).suffix in ('.py','.pt','.json') and (v5/p).is_file())
    for mod in list(sys.modules.values()):
        fname=getattr(mod,'__file__',None)
        if not fname:continue
        p=Path(fname).resolve()
        if p.suffix=='.py' and str(p).startswith(str(REPO.parent.parent)+'/'):paths.add(p)
    internal=[];external={}
    for p in sorted(paths):
        if REPO in p.parents:internal.append(p)
        else:external[os.path.relpath(p,REPO)]=file_hash(p)
    manifest=ROOT/'external_dependency_lock.json'
    unique_write(manifest,external)
    for phase in ('confirmation','replication'):
        freeze(phase,internal+[manifest],PROTOCOL)
        print(phase,verified(phase),len(internal),len(external),flush=True)
if __name__=='__main__':build()
