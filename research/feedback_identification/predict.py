"""Deploy the frozen observation-conditioned mixture on physical Open-200 streams."""
import json
from pathlib import Path

import numpy as np
from .candidates.adapter import proposal


class FeedbackCorrector:
    """One instance per trajectory. Expects the upstream seed-matched prior forecast."""
    def __init__(self, seed=42):
        path = Path(__file__).resolve().parent / 'experiments/frozen/reliability/models.json'
        self.weights = np.array(json.loads(path.read_text())[str(seed)]['weights'])
        self.reset()

    def reset(self):
        self.revealed = None
        self.next_issue_time = None
        self.reveal_time = None

    def issue(self, history, reference, issue_time):
        """Issue the entire 200-frame field before accepting its observation."""
        if self.reveal_time is not None:
            raise ValueError('Previous issue is awaiting its complete reveal')
        if not np.isfinite(issue_time) or (self.next_issue_time is not None and
                not np.isclose(issue_time, self.next_issue_time, rtol=0, atol=2e-5)):
            raise ValueError('Issue does not follow the last complete reveal')
        h = np.asarray(history, dtype='f4')
        ref = np.asarray(reference, dtype='f4')
        if h.shape != (1,2,20,32,64) or ref.shape != (1,10,2,20,32,64):
            raise ValueError('Expected parent H20 and blocked physical reference shapes')
        h = h.reshape(2,20,2048).transpose(1,0,2)
        ref = ref.reshape(10,2,20,2048).transpose(0,2,1,3).reshape(200,2,2048)
        if self.revealed is not None and not np.allclose(h,self.revealed[-20:],rtol=0,atol=2e-7):
            raise ValueError('History does not end at the last observed frame')
        q = proposal(h,self.revealed,ref)
        weight = self.weights[int(self.revealed is not None),:,None]
        z = (ref + weight*(q-ref)).astype('f4')
        if not np.isfinite(z).all():
            raise ValueError('Nonfinite issued field')
        self.reveal_time = float(issue_time) + 4.
        return z.reshape(1,10,20,2,32,64).transpose(0,1,3,2,4,5).copy()

    def reveal(self, observation, observed_through):
        """Ingest the complete Y200 only at the registered window end."""
        if self.reveal_time is None or not np.isclose(observed_through,self.reveal_time,rtol=0,atol=2e-5):
            raise ValueError('Expected the observation at the outstanding reveal time')
        y = np.asarray(observation,dtype='f4')
        if y.shape != (1,10,2,20,32,64) or not np.isfinite(y).all():
            raise ValueError('Expected one complete finite blocked Y200')
        self.revealed = y.reshape(10,2,20,2048).transpose(0,2,1,3).reshape(200,2,2048).copy()
        self.next_issue_time = self.reveal_time
        self.reveal_time = None
