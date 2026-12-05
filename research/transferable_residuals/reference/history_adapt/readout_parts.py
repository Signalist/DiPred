"""Factorial controls for numeric prior versus learned access to past errors."""
from pathlib import Path
import torch
from history import HistoryForecast,features,risk_logits,K,ROOT

class SeparatedHead(HistoryForecast):
    def from_features(self,fields):
        h,s,m,issued,risk=fields
        n,c,t,hh,ww=h.shape
        raw=h.flatten(1,2)
        evidence=risk.flatten(1,3) if self.arm=='learned_risk' else raw[:,:2*K*3]
        f=torch.cat((raw.asinh(),m[:,:,0].div(.1).asinh(),(s/.02).log().clamp(-12,8),evidence.asinh()),1)
        delta=self.head(self.encoder(f.contiguous(memory_format=torch.channels_last))).float().reshape(n,c,K,20,hh,ww)
        logits=2.5*delta.tanh()
        if self.arm=='explicit_only':logits=logits+risk_logits(risk)
        return m+s[:,:,None]*(logits.softmax(2)*issued).sum(2)
    def forward(self,x):
        return self.from_features(features(x))

def restore_parts(arm,seed=42,device='cuda'):
    m=SeparatedHead(arm)
    ck=torch.load(ROOT/f'{arm}_{seed}.pt',map_location='cpu')
    m.load_state_dict(ck['weights']);return m.to(device).eval().requires_grad_(False)

if __name__=='__main__':
    import importlib.util
    spec=importlib.util.spec_from_file_location('history_parts_train', Path(__file__).with_name('train.py'))
    train=importlib.util.module_from_spec(spec);spec.loader.exec_module(train)
    from fit_state import device
    device();train.HistoryForecast=SeparatedHead
    tr=train.source('fit');va=train.source('source_selection')
    tr=(*tr,train.prepare(tr[0]));va=(*va,train.prepare(va[0]))
    for seed in (42,7,109):
        for arm in ('learned_risk','explicit_only'):train.fit(arm,seed,1500,tr,va,'')
