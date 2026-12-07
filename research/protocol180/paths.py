import hashlib
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
common = subprocess.check_output(['git','rev-parse','--git-common-dir'],cwd=ROOT,text=True).strip()
SOURCE = Path(os.environ.get('DIPRED_PARENT',(ROOT/common).resolve().parent)).resolve()
CACHE = Path(os.environ.get('DIPRED180_CACHE',ROOT/'.cache/protocol180'))
PROTOCOL = HERE/'eval_protocol'
def sha(b):
    return hashlib.sha256(b).hexdigest()
def digest(p):
    return sha(Path(p).read_bytes())
def load(p):
    return json.loads(Path(p).read_text())
def save(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT,text=True).strip()
