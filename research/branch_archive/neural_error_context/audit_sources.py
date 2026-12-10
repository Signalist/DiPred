"""Verify local pristine upstream prompt snapshots against the pre-existing immutable source lock."""
import argparse
import hashlib
import json
from pathlib import Path
from dataset_v5 import ROOT

def run(cache):
    library=json.loads((ROOT.parent/'transferable_residuals/SOURCES.lock.json').read_text())
    read=[]
    for i,repo in enumerate(library['repositories'][:4]):
        for f in repo['files']:
            p=cache/f'repo{i}'/f['path'].replace('/','__')
            raw=p.read_bytes()
            assert hashlib.sha256(raw).hexdigest()==f['sha256']
            assert hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()==f['git_blob_sha1']
            txt=raw.decode(errors='replace')
            terms=['counterexample','verify','experiment','branch','proceed','pivot','validation','decision']
            lines=[(j,line.strip()[:160]) for j,line in enumerate(txt.splitlines(),1) if any(k in line.lower() for k in terms)]
            read.append(dict(repo=repo['repo'],commit=repo['commit'],license=repo['license'],path=f['path'],sha256=f['sha256'],lines=len(txt.splitlines()),adoption=repo['adoption'],matched_sections=[j for j,_ in lines[:8]]))
    out=dict(inherits='../transferable_residuals/SOURCES.lock.json',verified_prompt_sources=read,project_adaptations=['Separate branches and declared refutations for signed context, adaptation, spatial transport and fair combinations.','Physical error and data provenance govern advancement. Budget is a rolling screen; no forced short stop.','No execution of upstream agent programs.'],neighbors=[{'name':'FFORMA','url':'https://robjhyndman.com/publications/fforma/','use':'Fit error-based XGBoost arbitration with identical candidate libraries and legal retrospective features; also train direct convex stacking.'},{'name':'ICON','url':'https://arxiv.org/abs/2304.07993','use':'Within-prefix causal proxy/past-observation pairs; distinguish genuine residual correction outside a fixed library from prompted prediction.'},{'name':'Synapse: Adaptive Arbitration of Complementary Expertise in Time Series Foundational Models','url':'https://arxiv.org/abs/2511.05460','use':'Compare a clearly labelled point-forecast adaptation sharing the current trajectory and no future feedback. See combination documentation for source verification.'},{'name':'Test-time Generalization for Physics through Neural Operator Splitting','url':'https://arxiv.org/abs/2602.00884','use':'Contrast identifying physical dynamics with source-directed calibration of an issued reference; our protocol has a single short observed trajectory.'}])
    (ROOT/'SOURCES.lock.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('cache',type=Path);run(p.parse_args().cache)
