"""Replay a real single-prefix issue and count native denoising calls."""
import json
from pathlib import Path
import torch
from common import legal
from external_data import ROOT,CACHE
from issue_anchored import AnchoredIssue
from state_data import file_hash


def verify():
    torch.set_grad_enabled(False)
    r=json.loads((ROOT/'reserve_cache.json').read_text())['records'][0]
    d=torch.load(CACHE/'reserve'/r['cache'],map_location='cuda')
    issue=AnchoredIssue();calls=[]
    hook=issue.direct.native.net.net.register_forward_hook(lambda *_:calls.append(1))
    single=issue.predict(d['x'][:1]);hook.remove()
    assert len(calls)==4,len(calls)
    batch=issue.predict(d['x'])
    z=legal(d['x'],d['b'],d['v'])
    cached=d['v']+issue.head(z,issue.scale.scale(z))
    max_abs=(batch-cached).abs().max().item()
    assert torch.allclose(batch,cached,rtol=1e-6,atol=1e-7),max_abs
    discrepancy=float((single-cached[:1]).square().mean())
    risk=float((single-d['y'][:1]).square().mean())
    assert discrepancy<1e-6*risk
    result=dict(file=r['file'],origin=r['origins'][0],cached_batch_input_hash=r['x_sha256'],cache_sha256=r['sha256'],max_abs_matched_batch_difference=max_abs,
                single_vs_batched_mse=discrepancy,single_vs_batched_max_abs=float((single-cached[:1]).abs().max()),
                single_native_calls=len(calls),shape=list(single.shape),single_mse=risk)
    (ROOT/'anchored_issue_check.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':verify()
