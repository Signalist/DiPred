"""Record immutable code files actually consulted. No private data are sent."""
import concurrent.futures
import hashlib
import json
from pathlib import Path

import requests

ROOT=Path(__file__).resolve().parent
NEW=[
 ('jingyio/awesome-research-prompt','7c2df809d51c6f81358caf568f92226b7f3ab4eb',['prompts/design/hypothesis-stress-test.md','prompts/design/minimal-decisive-experiment.md'],'State a competing explanation and a decision-changing test.'),
 ('jerryfane/research-loop','125ca3a6b18b2fe867456806d20847637947175a',['program.md','templates/hypothesis.md'],'Register legal information, file split, promotion rule and recovery.'),
 ('marcelkollovieh/TSFlow','ff893176a41a1037f63efae674aab71480eee7d0',['README.md','tsflow/utils/gaussian_process.py'],'Temporal Gaussian process priors. Adapt a fit-matched RBF temporal kernel on whole fields and compare empirical separable covariance.'),
 ('Yanfeng-Yang-0316/Conditionally_whitened_generative_models','5cc4f24569d14b4ed471b914e66cd112045e64bc',['README.md','cw_flowts.py'],'Conditional covariance before normalized-space training and physical-coordinate inversion. Compare conditional temporal Gaussian whitening and scale-only conditioning. Official link is present in arXiv HTML v3.')
]


def get(item):
    repo,c,files,use=item
    api='https://api.github.com/repos/'+repo
    md=requests.get(api,timeout=20);md.raise_for_status()
    tree=requests.get(api+'/git/trees/'+c+'?recursive=1',timeout=20);tree.raise_for_status()
    ids={r['path']:r['sha'] for r in tree.json()['tree']}
    rows=[]
    for f in files:
        url='https://raw.githubusercontent.com/'+repo+'/'+c+'/'+f
        response=requests.get(url,timeout=25);response.raise_for_status()
        raw=response.content
        h=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        assert ids[f]==h
        print(repo,f,' | '.join(x.strip()[:95] for x in response.text.splitlines() if any(k in x.lower() for k in ['whit','covariance','kernel','hypothes','decision']))[:320],flush=True)
        rows.append(dict(path=f,git_blob_sha1=h,sha256=hashlib.sha256(raw).hexdigest(),url=url))
    return dict(repo=repo,commit=c,license=(md.json().get('license') or {}).get('spdx_id','No license reported by GitHub'),files=rows,adoption=use)


if __name__=='__main__':
    prior=json.loads((ROOT.parent/'conditional_residual_transport/SOURCES.lock.json').read_text())
    prior['inherited_source']='conditional-residual-transport@1db2baf9; immutable source records retained'
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        prior['repositories'].extend(list(pool.map(get,NEW)))
    prior['papers'].extend([dict(title='Flow Matching with Gaussian Process Priors for Probabilistic Time Series Forecasting',url='https://arxiv.org/abs/2410.03024',repository=NEW[2][0]),dict(title='Conditionally Whitened Generative Models for Probabilistic Time Series Forecasting',url='https://arxiv.org/html/2509.20928v3',repository=NEW[3][0])])
    (ROOT/'SOURCES.lock.json').write_text(json.dumps(prior,indent=2)+'\n')
