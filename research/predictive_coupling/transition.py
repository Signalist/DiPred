"""Post-reveal coefficient transition, B only. Fit or evaluate with separate commands."""
import argparse
import torch
import pandas as pd
from research.physical_state.data import ROLES
from research.physical_state.score import Scores
from .spectrum import NC, RANK, Spectrum, hermitian, permute
from .fit import OUT, tapes
from .evaluate import KEYS, extra

ARMS = ('state','direct_state','past_pc','shuffle_state')

class Transition:
    def __init__(self):
        self.context = Spectrum('B','context')
        self.f = self.context.f
        w = Spectrum('B','spectral').w[:,NC:]
        self.basis = torch.linalg.svd(w, full_matrices=False)[2][:,:RANK].contiguous()
        self.source = None

    def features(self, r):
        return self.f.transform(r - r.mean(2,keepdim=True))

    def train(self):
        uv, rows, tape = tapes('fit','B')
        grams = torch.zeros(2,4,80,80,device='cuda',dtype=torch.complex128)
        for i in range(0,len(rows),4):
            seq = uv[i:i+4].cuda()
            group = rows[i:i+len(seq)]
            h = seq[:,:,:20]
            prev = self.features(torch.zeros_like(h))
            for j in range(9):
                b,p = tape[i:i+len(h),j].cuda().unbind(1)
                q = self.context.issue(h,torch.zeros_like(h),b,p,j,group)
                h = seq[:,:,20*j+20:20*j+40]
                now = self.features(h-q)
                if j:
                    shuffled = permute(prev,group,j)
                    for v,obs in enumerate((prev,shuffled)):
                        x = torch.cat([obs,now],-1).to(torch.complex128)
                        for k in range(4):
                            values = x[:,self.f.bands==k].flatten(0,1)
                            grams[v,k] += values.mH @ values
                prev = now
        heads = {arm:[] for arm in ARMS}
        for k, target_basis in enumerate(self.basis):
            target_basis = target_basis.to(torch.complex128)
            for arm in ARMS:
                gram = grams[int(arm=='shuffle_state'),k]
                xx, xy = gram[:40,:40],gram[:40,40:]
                enc = target_basis
                if arm=='past_pc':
                    _, vectors = torch.linalg.eigh(hermitian(xx))
                    enc = vectors[:,-RANK:].mH
                cov = hermitian(enc @ xx @ enc.mH)
                prior = .01 * cov.diagonal().real.mean() * torch.eye(RANK,device='cuda')
                transition = torch.linalg.solve(cov + prior,enc @ xy @ target_basis.mH)
                heads[arm].append((enc.to(torch.complex64).cpu(),transition.to(torch.complex64).cpu()))
        torch.save(heads,OUT/'transition-B.pt')

    def load(self):
        self.source = {k:[(a.cuda(),t.cuda()) for a,t in v]
            for k,v in torch.load(OUT/'transition-B.pt').items()}

    def adjustment(self, prev, j, rows, arm):
        obs = permute(prev,rows,j) if arm=='shuffle_state' else prev
        delta = torch.empty_like(prev)
        for k,(enc,t) in enumerate(self.source[arm]):
            use = self.f.bands==k
            dec = self.basis[k]
            if arm=='direct_state':
                delta[:,use] = obs[:,use] @ (enc.mH @ t @ dec)
            else:
                delta[:,use] = ((obs[:,use] @ enc.mH) @ t) @ dec
        a = self.f.inverse(delta)
        return a - a.mean(2,keepdim=True)

    def evaluate(self,role):
        uv, rows, tape = tapes(role,'B')
        scores = Scores(rows)
        extras = []
        for i in range(0,len(rows),5):
            group = rows[i:i+5]
            initial = uv[i:i+5,:,:20].cuda()
            h = initial
            prev = self.features(torch.zeros_like(h))
            last = {arm:initial[:,:,-1] for arm in ARMS}
            for j in range(9):
                b,p = tape[i:i+len(h),j].cuda().unbind(1)
                q = self.context.issue(h,torch.zeros_like(h),b,p,j,group)
                published = {arm:q+self.adjustment(prev,j,group,arm) for arm in ARMS}
                y = uv[i:i+len(h),:,20*j+20:20*j+40].cuda()
                for arm,pred in published.items():
                    scores.add(i,j,arm,pred,y,initial)
                    extras.extend(extra(pred,y,last[arm],h[:,:,-1]).reshape(-1,3).tolist())
                    last[arm] = pred[:,:,-1]
                prev = self.features(y-q)
                h = y
        df=pd.DataFrame(scores.blocks,columns=KEYS+scores.keys)
        df[['phase_dynamic','increment','boundary']]=extras
        df.to_csv(OUT/f'transition-{role}-blocks.csv.gz',index=False,float_format='%.10g')
        pd.DataFrame(scores.frames,columns=KEYS+['frame','mse']).to_csv(
            OUT/f'transition-{role}-frames.csv.gz',index=False,float_format='%.10g')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=('fit','score'))
    ap.add_argument('roles',nargs='*')
    args=ap.parse_args()
    with torch.no_grad():
        model=Transition()
        if args.action=='fit':
            model.train()
        else:
            model.load()
            for role in args.roles or ROLES:
                model.evaluate(role)
                print(role,flush=True)
