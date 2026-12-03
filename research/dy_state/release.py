"""Validate score coverage and assemble a portable evidence directory."""
import argparse
import platform
import shutil
import torch
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from ..dy_residual.data import digest, read_json, save_json
from .common import ARMS,CFG,HERE,OLD,OUT
from .score import freeze


def publish(protocol, destination):
    src = OUT/protocol
    dest = destination/protocol
    dest.mkdir(parents=True,exist_ok=True)
    assert read_json(src/'lock.json') == freeze(protocol)
    metric = pd.read_csv(src/'trajectory-lead.csv.gz')
    expected = {'cross':{'fit':41,'selection':5,'assessment':12},
                'same':{'fit':23,'selection':9,'assessment':9}}[protocol]
    for role,n in expected.items():
        part = metric[metric.role==role]
        groups = part.groupby(['seed','arm','file']).lead
        assert len(part)==n*len(CFG['seeds'])*(len(ARMS)+1)*20
        assert groups.nunique().eq(20).all() and part.file.nunique()==n
        assert set(part.seed)==set(CFG['seeds']) and set(part.arm)=={'Native',*ARMS}
    scores = pd.read_csv(src/'scores.csv')
    rounds = pd.read_csv(src/'selected-candidates.csv')
    sel = scores[(scores.seed!='mean') & ~scores.arm.isin(['Native','SimpleRes'])].copy()
    sel['seed'] = sel.seed.astype(int)
    sel['dst'] = np.where(sel.arm.str.endswith('loop'),'F4','F1')
    match = rounds.merge(sel,on=['role','seed','arm','dst'],validate='many_to_one')
    assert len(match)==2*len(CFG['seeds'])*4
    for a,b in [('path_mse','mse'),('endpoint_mse','endpoint')]:
        np.testing.assert_allclose(match[a],match[b],rtol=3e-6,atol=1e-12)
    for fig in ('lead-mse.png','lead-rate.png'):
        assert Image.open(src/fig).size==(1600,640)
    for file in sorted(src.iterdir()):
        if file.is_file():
            shutil.copy2(file,dest/file.name)
    with tarfile.open(dest/'models.tar.gz','w:gz') as out:
        for seed in CFG['seeds']:
            folder = src/str(seed)
            (dest/str(seed)).mkdir(exist_ok=True)
            shutil.copy2(folder/'training.json',dest/str(seed)/'training.json')
            for f in sorted(folder.glob('*.pt')):
                out.add(f,arcname=f'{seed}/{f.name}')
    print('verified and packaged',protocol,len(metric),'trajectory/lead scores',flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('destination',type=Path)
    p.add_argument('protocols',nargs='+',choices=['same','cross'])
    args = p.parse_args()
    args.destination.mkdir(parents=True,exist_ok=True)
    receipts = {name:read_json(OLD/f'cache-{name}.json') for name in ('fit','selection','assessment')}
    cpu = next((line.split(':',1)[-1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')),platform.machine())
    save_json(args.destination/'provenance.json',dict(prior_commit='6f8993fd255256fbc29ba0637ac97dc904ae1238',
              cache_sha256={k:r['cache_sha256'] for k,r in receipts.items()},
              native_sha256=receipts['fit']['native']['checkpoint_sha256'], cpu=cpu,threads=4,
              python=platform.python_version(),torch=str(torch.__version__),numpy=np.__version__,pandas=pd.__version__,
              rng_seeds=CFG['seeds'],protocol_sha256=digest(HERE/'protocol.json')))
    for protocol in args.protocols:
        publish(protocol,args.destination)
    for f in OUT.glob('*.log'):
        if f.name=='remote-integration.log':
            continue
        (args.destination/f.name).write_text(''.join(line.rstrip()+'\n' for line in f.read_text().splitlines()))
    files = sorted(f for f in args.destination.rglob('*') if f.is_file() and f.name!='SHA256SUMS')
    (args.destination/'SHA256SUMS').write_text(''.join(f'{digest(f)}  {f.relative_to(args.destination)}\n' for f in files))
