"""Package just the historical stack's immutable normalizer, so deployment does not need training Gram matrices."""
import torch
from .register import HERE, RESULT, ROOT, read, save, sha

def main():
    from research.causal_amplitude.adapt import setup
    from research.reset_innovation.common import path_stats
    scales=setup('dipred')['full_scale'].cpu()
    path=RESULT/'stack-normalizer.pt'
    torch.save(scales,path)
    save(RESULT/'stack-normalizer.json',dict(sha256=sha(path.read_bytes()),
        source_grams={str(path_stats('dipred','fit',i).relative_to(ROOT)):sha(path_stats('dipred','fit',i).read_bytes()) for i in range(5)}))

def legacy():
    from research.causal_amplitude.validation import get_model
    from research.causal_amplitude.source import OUT
    from research.reset_innovation.common import previous
    m=get_model('dipred')
    m['b']=m['dirs'][read(OUT/'probe-lock-dipred.json')['direction']]
    m['ck']=previous('dipred');m['ck']['mu']=m['ck']['mu'].cuda()
    path=RESULT/'stack-normalizer.pt'
    if sha(path.read_bytes())!=read(RESULT/'stack-normalizer.json')['sha256']:raise ValueError('Stack normalizer identity')
    m['full_scale']=torch.load(path,map_location='cuda')
    return m
if __name__=='__main__':main()
