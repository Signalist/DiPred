"""Open the sealed outer once, for a predetermined list of models with frozen weights."""
import sys
import importlib.util
import torch
from research.horizon_scale.model import Head
from ..models import Conv
from ..eval_protocol.engine import evaluate,setup
from ..train import SEEDS,restore
from ..paths import *

def install(task,row):
    if row.get('code'):
        name=f'research.protocol180.candidates.{task}.model'
        p=HERE/row['code'];assert digest(p)==row['code_sha']
        spec=importlib.util.spec_from_file_location(name,p)
        mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)

class SealedConv(Conv):
    def __init__(self, config, checkpoint):
        kind = config['name']
        self.net = Head('old' if kind == 'simple' else 'direct',
                        0 if kind == 'simple' else 48, 20).cuda()
        self.net.load_state_dict(torch.load(checkpoint, map_location='cuda')['state'])
        self.lr = config.get('lr_online', 0.0)
        self.seal()


def sealed_model(task, config, seed, checkpoint):
    if config['name'] in ('simple','patch'):
        return SealedConv(config,checkpoint)
    return restore(task,config,seed,checkpoint)

def main(task):
    lock=load(HERE/'results/outer-lock.json')
    for arm,row in lock[task]['arms'].items():
        install(task,row)
        for seed in SEEDS:
            path=HERE/'results/checkpoints'/row['checkpoints'][str(seed)]
            assert digest(path)==path.stem
            cfg=row['config'];net=sealed_model(task,cfg,seed,path)
            folder=CACHE/'outer'/task/arm/str(seed)
            # Retry only an incomplete deployment. All handles are bound to this lock.
            receipt=folder/'complete.json';key=digest(HERE/'results/outer-lock.json')
            if receipt.exists() and load(receipt)['lock']==key:continue
            score=evaluate(task,'outer',arm,seed,net,folder,writeback=row.get('writeback',cfg['writeback']),skip=row.get('skip'))
            save(receipt,dict(lock=key,checkpoint=path.stem,scores=score.to_dict()))
        print(task,arm,flush=True)
if __name__=='__main__':main(sys.argv[1])
