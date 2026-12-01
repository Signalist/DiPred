"""Search readable scientific workspace metadata, retaining ambiguous mentions separately from proved roles."""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from collections import Counter

OUT=Path(__file__).resolve().parent/'results'
FILE=re.compile(rb'(?<![0-9.])(?:[0-9]+(?:[._-][0-9]+)*)\.h5\b')
VIV=re.compile(rb'reduced_velocity_[0-9]{4}\.npz|10\.57745/HPA87O|zenodo\.20765567',re.I)
PREFIXES=('DiPred+ResCrct','DPOT+VAE+Di','NHP-PDE','TransPDE','OLD')
FORMATS=('*.json','*.csv','*.csv.gz','*.jsonl','*.yaml','*.yml','*.py','*.md','*.log','*.txt','*.sh')
EXCLUDE=('.git','.app','.sunnel','node_modules','site-packages','__pycache__','py38','vendor','hf_dataset')
def run(root):
    cmd=['rg','--files','--null','--hidden','--no-ignore']
    for pattern in FORMATS:cmd.extend(['-g',pattern])
    for folder in EXCLUDE:cmd.extend(['-g','!**/'+folder+'/**'])
    for pattern in ('!**/wake_audit/**','!**/.cache/wake-audit/**','!**/.cache/corr-publish-*/**','!**/.cache/cuda/**',
                    '!**/hf-datasets-cache/**','!**/anaconda*/**','!**/miniconda*/**','!**/conda-meta/**','!**/.venv/**'):
        cmd.extend(['-g',pattern])
    p=subprocess.run(cmd+list(PREFIXES),cwd=root,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    denied=sorted(set(x.split(': Permission denied')[0].removeprefix('rg: ') if hasattr(str,'removeprefix') else x.split(': Permission denied')[0][4:] for x in p.stderr.decode(errors='replace').splitlines()))
    totals=Counter();hits=[];ignored=[]
    for rel in sorted(os.fsdecode(v) for v in p.stdout.split(b'\0') if v):
        path=root/rel;top=rel.split('/')[0];totals[top]+=1
        if not path.is_file():continue
        try:
            # Binary raw fields and weights have separate identity manifests. Text matches alone cannot prove leakage.
            reader=gzip.open if rel.endswith('.gz') else open
            ids=set();markers=set();digest=hashlib.sha256();prev=b''
            with reader(path,'rb') as f:
                for buf in iter(lambda:f.read(2**20),b''):
                    digest.update(buf)
                    text=prev+buf
                    ids.update(m.group().decode() for m in FILE.finditer(text))
                    markers.update(m.group().decode().lower() for m in VIV.finditer(text))
                    prev=buf[-96:]
            if ids or markers:hits.append((rel,digest.hexdigest(),'|'.join(sorted(ids)), '|'.join(sorted(markers))))
        except (OSError,EOFError) as e:ignored.append([rel,type(e).__name__])
    with gzip.open(OUT/'workspace_evidence.csv.gz','wt',newline='') as f:
        w=csv.writer(f);w.writerow(('path','sha256_decoded_text','mentioned_h5_ids','viv_or_shang_markers'));w.writerows(hits)
    (OUT/'workspace_scope.json').write_text(json.dumps(dict(roots=PREFIXES,extensions=FORMATS,excluded=EXCLUDE,
        command=cmd+list(PREFIXES),inventoried=totals,matching_artifacts=len(hits),walk_errors=denied,read_errors=ignored),
        indent=2)+'\n')
    print('metadata inventory',sum(totals.values()),'matching',len(hits),'walk errors',len(denied),'read errors',len(ignored),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root.resolve())
