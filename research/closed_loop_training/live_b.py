"""CL-7 stream with a complete half- or quarter-window publication before each reveal."""
import torch
try:
    from .overlap_kernel import inputs, queries, issue as quarter
except ImportError:  # Pinned CL checkout imports this module by its file directory.
    from overlap_kernel import inputs, queries, issue as quarter

class BForecast:
    def __init__(self,reference,native,history,weights,arm='late_only',rows=None):
        if arm not in ('late_only','unmeasured','direct','continuation','scrambled','fixed','stop','full'):
            raise ValueError(arm)
        self.reference,self.native,self.arm=reference,native,arm
        self.rows=rows
        if arm=='scrambled' and (rows is None or len(rows)!=len(history)):raise ValueError('Missing permutation identities')
        reference.reset(history)
        self.h=reference.h.clone()
        self.weights=weights.detach().to(self.h)
        self.prev=None
        self.pending=False
        self.j=0

    @torch.no_grad()
    def issue(self):
        if self.pending or self.j>=9:raise RuntimeError('No issue available')
        s=self.reference.issue()
        if self.arm in ('fixed','stop','full'):
            p=quarter(self.native,self.h,s,self.weights,self.arm)
        else:
            prev=None if self.arm=='late_only' else self.prev
            v=inputs(queries(self.native,prev,self.h,s),self.arm,self.rows,self.j)
            d=(v@self.weights).reshape(len(s),32,64,2,20).permute(0,3,4,1,2)
            p=s+d
        self.pending=True
        self.j+=1
        return p.clone()

    def reveal(self,truth):
        if not self.pending:raise RuntimeError('Issue first')
        if truth.shape!=self.h.shape or not truth.isfinite().all():raise ValueError('Expected complete measured window')
        self.reference.score_and_reveal(truth)
        self.prev,self.h=self.h,truth.detach().to(self.h).contiguous().clone()
        self.pending=False
