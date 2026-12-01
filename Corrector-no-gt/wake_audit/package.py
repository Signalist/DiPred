"""Assemble the double-blind supplement from explicit files and published identities."""
import argparse
import ast
import csv
import hashlib
import json
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent


def functions(path, names):
    text = path.read_text()
    nodes={n.name:n for n in ast.parse(text).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
    selected=[]
    for name in names.split():
        node=nodes[name]
        start=min([d.lineno for d in node.decorator_list]+[node.lineno])-1
        selected.extend(text.splitlines()[start:node.end_lineno]+[""])
    return "\n".join(selected)


def build(dest):
    files={}
    def put(key,data):
        files[key]=data if isinstance(data,bytes) else data.encode()
    def include(path):
        put(str(path.relative_to(STUDY)),path.read_bytes())
    def module(key,imports,source,names):
        put(key,imports.strip()+"\n\n"+functions(STUDY/source,names))
    lock=json.loads((HERE/"results/model_lock.json").read_text())
    for key,expected in lock["assets"].items():
        path=STUDY/key
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        include(path)
    for name in ("lock.py","analysis.py","manufactured.py","reclock.py","curves.py","substitute.py",
                 "figures.py","paper_numbers.py","verify_release.py","results/model_lock.json","results/model_lock.sha256"):
        include(HERE/name)
    for path in (STUDY/"long_piv/vendor").iterdir():
        if path.is_file():include(path)
    for name in ("long_piv/backbone.py","complement/facility_data.py","complement/results/stopping_forced_42.json"):
        include(STUDY/name)
    for name in ("wake_audit","complement","long_piv","long_piv/vendor","reliability"):
        put(name+"/__init__.py","")
    for disk,key in [("data.py","complement/data.py"),("get_tank.py","get_tank.py"),
                     ("prepare_source.py","prepare_source.py"),("README.md","README.md")]:
        put(key,(HERE/"portable"/disk).read_bytes())
    put("requirements.txt","numpy>=1.22,<2\npandas>=1.4,<3\ntorch>=1.13,<2.6\npyarrow>=10\nrequests>=2.25\nmatplotlib>=3.5\n")
    # This is the archived trainer's device configuration.
    put("reliability/backbone.py", "import torch\n\ndef configure():\n    torch.set_num_threads(4)\n    torch.backends.cudnn.deterministic = True\n    torch.backends.cudnn.allow_tf32 = False\n    torch.backends.cuda.matmul.allow_tf32 = False\n")
    put("long_piv/io_data.py",'''from complement.data import WEIGHTS, OUT as RESULTS, SEEDS, records, read
import numpy as np
def train_cache(domain):
    if domain!="forced":raise ValueError("This archive contains the forced-source trainer.")
    rows=[dict(r,start=s) for r in records("forced_fit") for s in np.linspace(0,3730,6,dtype=int)]
    return read(rows,0,260).cpu().numpy()[None]
''')
    module("complement/memory.py","import torch","conditional_rollout/memory.py","flatten unflatten")
    module("complement/policy.py","import torch\nfrom .memory import flatten","complement/policy.py","proj perp polar risk_features")
    module("complement/stopping.py","import torch\nfrom .policy import risk_features","complement/stopping.py","covariates")
    module("complement/references.py", "import numpy as np\nimport torch\nfrom long_piv import backbone\nfrom .memory import flatten,unflatten\nfrom .data import WEIGHTS,OUT,SEEDS,records,read,storage",
           "complement/references.py","forced_backbones fit_library Native Reference")
    key="complement/references.py"
    # Limit these historical adapters to the declared case. The forced branch is unchanged.
    text=files[key].decode()
    t0=text.index("        elif kind=='dipred':")
    t1=text.index("    def scale", t0)
    text=text[:t0]+'        else:raise ValueError(kind)\n'+text[t1:]
    text=text.replace("if domain=='station':self.source=tensors()","if domain!='forced':raise ValueError(domain)")
    p=text.index("        if self.domain=='station':");q=text.index("        else:",p)
    t=text.index("        return dict(R=",q)
    text=text[:p]+''.join(line[4:] for line in text[q:t].splitlines(keepends=True)[1:])+text[t:]
    put(key,text)
    module("complement/followup.py","import json\nimport torch\nfrom .data import OUT\nfrom .references import Reference,Native\nfrom .stopping import covariates",
           "complement/followup.py","model ConditionalHandoff")
    ids={(r["domain"],r["kind"],r["file"]):r for r in csv.DictReader((HERE/"results/record_history.csv").open())}
    roles={}
    for tag in ("forced_fit","forced_dev","forced_test"):
        rows=json.loads((STUDY/"complement"/"results"/("data_"+tag+".json")).read_text())
        for row in rows:
            ident=ids[row["domain"],row["kind"],row["file"]]
            row.update({k:ident[k] for k in ("object","object_sha256","payload_sha256")})
        roles[tag]=rows
    put("source_cases.json",json.dumps(roles,indent=2)+"\n")
    for p in (HERE/"results").iterdir():
        if p.name.startswith(("eval_","clock_","curve_","latency_","manufactured","interventions_","frequency_","reclock_",
                              "by_condition","comparisons","accuracy_cost","substitution_","timing.","small_training","source_selection","physical_units","horizon_parity","release_checks")):include(p)
    # Remove search-resolvable author commit IDs from the review copy. Retain all scientific bytes.
    tag = "wake_audit/REGISTRATION.md"
    files[tag] = files[tag].replace(("Starting point "+lock["base"]+". ").encode(), b"")
    for token in ("base","identity_registration"):
        files["wake_audit/lock.py"] = files["wake_audit/lock.py"].replace(lock[token].encode(),b"withheld-for-double-blind-review")
        lock[token] = "withheld-for-double-blind-review"
    lock["assets"][tag] = hashlib.sha256(files[tag]).hexdigest()
    manifest = (json.dumps(lock, indent=2, sort_keys=True)+"\n").encode()
    put("wake_audit/results/model_lock.json",manifest)
    put("wake_audit/results/model_lock.sha256",hashlib.sha256(manifest).hexdigest()+"\n")
    import re
    bad=re.compile(rb"/cpfs01/|wangxiyun|github\.com/Signalist|DiPred\+ResCrct",re.I)
    for k,v in files.items():
        if bad.search(v):raise RuntimeError("identifying string in "+k)
    put("SHA256SUMS","".join(hashlib.sha256(v).hexdigest()+"  "+k+"\n" for k,v in sorted(files.items())))
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for k,v in sorted(files.items()):
            info=zipfile.ZipInfo(k,(2026,1,1,0,0,0));info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,v)
    tmp.replace(dest)
    print(dest,len(files),dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("dest",type=Path);build(p.parse_args().dest)
