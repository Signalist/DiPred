"""Freeze the strong no-update comparator on sources independently of later supplementary controls."""
from pathlib import Path
import hashlib,json,torch
from shadow_data import HERE,sha,get,device
from shadow_net import Shadow
from no_support import without_support
from strong_anchor import StrongHistory,load
from train_shadow import NAMES

@torch.inference_mode()
def main():
    device();fold=HERE/'strong';file=fold/'no_update_42_900.pt';ck=torch.load(file,map_location='cpu');assert ck['step']<=ck['budget']==900
    n=Shadow('no_update').cuda().eval();n.load_state_dict(ck['weights']);dat=load('source_selection');a=dat['arrays'];x,b,f,g,h,y=[a[k][:2].cuda() for k in NAMES]
    direct=n(x,b,f,g,h);simplified=without_support(n,x,b,h);diff=(direct-simplified).abs().max().item();assert diff<1e-7
    # Single stable lookup for use by other panel evaluators regardless of ongoing archive generation.
    d=dict(center='strong',models={'no_update_42_900':dict(sha256=sha(file),step=ck['step'],arm=ck['arm'],budget=ck['budget'])},source_only=True,weights_file=file.name,
           source_risks=ck['parts'],common=ck['criterion'],equivalence_full_vs_no_support=diff,ff6_not_used=True,
           implementation={p.name:sha(p) for p in (HERE/'shadow_net.py',HERE/'no_support.py',HERE/'issue_shadow.py',HERE.parent/'fixed_history/core.py')},
           history_checkpoint_ids=json.loads((fold/'source_selection_identity.json').read_text())['deep'])
    p=fold/'ordinary_comparator.json';p.write_text(json.dumps(d,indent=2)+'\n');print(json.dumps({k:d[k] for k in ['source_risks','common','equivalence_full_vs_no_support']}))
if __name__=='__main__':main()
