import torch

class Stream:
    """Initial observation at t=0..19. issue() commits the next 20 frames. B requires reveal between issues."""
    def __init__(self, provider, method, protocol, observed, head=None):
        if protocol not in ('A','B') or (method in ('stack','P0','P1','P2') and protocol!='B'):
            raise ValueError('Invalid protocol')
        if observed.ndim!=5 or observed.shape[1:]!=(2,20,32,64) or not torch.isfinite(observed).all():
            raise ValueError('Expected finite observed physical [N,2,20,32,64]')
        self.provider,self.method,self.protocol,self.head = provider,method,protocol,head
        self.x = self.h = observed.detach().clone()
        self.j = 0
        self.pending = self.feedback = self.issued = self.state = self.prev_history = None
        self.stack = provider.stack(len(observed),method) if method in ('stack','P0','P1','P2') and not hasattr(provider,'fields') else None

    def issue(self):
        if self.pending is not None or self.j>=9:
            raise RuntimeError('Outstanding publication or end of 180 frames')
        with torch.no_grad():
            base = self.stack.issue(self.h) if self.stack else self.provider.issue(self.method,self.x,self.h,self.j)
        self.last_base = base.detach()
        p = self.last_base
        if self.head is not None:
            d,z = self.head(self.h,p,self.j,self.feedback,self.issued,self.prev_history,self.state)
            p = p+d
            self.state = tuple(item.detach() for item in z)
        self.prev_history = self.h
        self.issued = p.detach().clone()
        if self.protocol=='A':
            self.h = self.issued
        else:
            self.pending = self.issued
        self.j += 1
        return p

    def reveal(self, truth):
        if self.protocol!='B' or self.pending is None:
            raise RuntimeError('Reveal requires an outstanding B publication')
        if truth.shape!=self.pending.shape or not torch.isfinite(truth).all():
            raise ValueError('Require one complete finite block')
        truth=truth.detach().to(self.pending).clone()
        if self.stack: self.stack.reveal(truth)
        self.feedback = truth-self.pending
        self.h=truth
        self.pending=None
