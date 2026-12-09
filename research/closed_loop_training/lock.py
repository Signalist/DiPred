"""Freeze prespecified model families, validate each weight before panel replay."""
import argparse
import json
from .core import OUT, dump, sha

def groups():
    seeds=(42,7,109)
    core=[]; follow=[]; affine=[]
    for regime in ('offline','stop','full'):
        for kind in ('inverse','direct'):
            core.append(f'A-corr-{kind}-{regime}-s42-n48-h2')
        core.extend(f'A-corr-direct-{regime}-s{s}-n144-h2-allfit' for s in seeds)
        follow.append(f'A-corr-direct-{regime}-s42-n20000-h2-allfit-wall15')
    core.extend(f'A-corr-raw-offline-s{s}-n144-h2-allfit' for s in seeds)
    core.extend(f'A-corr-{kind}-stop-s42-n48-h2-space' for kind in ('direct','inverse'))
    core.append('A-corr-direct-stop-s42-n48-h2-noaction')
    core.extend(f'A-corr-direct-{kind}-s42-n64-h2-allfit' for kind in ('pairedclean','pulsefit'))
    follow.extend(f'A-corr-inverse-full-s{s}-n144-h2-allfit' for s in seeds)
    follow.extend(f'A-corr-direct-full-s{s}-n144-h2-noaction-allfit' for s in seeds)
    for kind in ('inverse','direct'):
        affine.extend(f'A-affine-{kind}-{regime}-s42-n48-h2' for regime in ('offline','stop'))
    stack=[f'B-stack-{kind}-offline-s{s}-n144-h2{extra}-allfit' for s in seeds
           for kind,extra in (('inverse',''),('direct',''),('direct','-noaction'))]
    return dict(core=core,follow=follow,h3=[f'A-corr-direct-{k}-s{s}-n96-h3-allfit' for s in seeds for k in ('offline','stop','full')],cold=[f'A-corr-direct-{k}-s42-n20000-h2-allfit-cold60' for k in ('offline','stop','full')],affine=affine,affineab=['A-affine-direct-stop-s42-n48-h2-noaction'],stack=stack)

def freeze(shard):
    names=groups()[shard]
    hashes={}
    for name in names:
        digest=sha(OUT/(name+'.pt'))
        assert digest==json.loads((OUT/(name+'.json')).read_text())['weight_sha']
        hashes[name]=digest
    source_only=[n for n in names if ('-n48-' in n and ('A-corr' in n or 'inverse' in n or 'noaction' in n)) or '-n64-' in n]
    data=dict(primary_A='A-corr-direct-full, 41 fit files, 144 updates, all three seeds; paired tests vs stop and offline',
              primary_B='staggered/late_only, CL-7, all three fit masks; see b-decision.json',
              gate='protocol.json, all cohorts known, equal file weight, no per-file or per-panel selection',
              source_only=source_only,runs=hashes)
    path=OUT/f'candidate-lock-{shard}.json'
    if path.exists():assert json.loads(path.read_text())==data
    else:dump(path,data)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('shards',nargs='+',choices=groups())
    for shard in ap.parse_args().shards:freeze(shard)
