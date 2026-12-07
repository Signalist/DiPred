"""Load a sealed 180-frame deployment; inputs and outputs are physical u/v arrays."""
import numpy as np
import torch

from research.structured_residual.core import Native
from .eval_protocol.engine import setup
from .paths import HERE, digest, load
from .release.outer import install, sealed_model
from .session import Session
from .train import SEEDS


class Predictor:
    """Use one instance per live stream. Each reset starts an independent episode."""
    def __init__(self, task, seed=42, arm=None):
        if task not in ('A', 'B') or seed not in SEEDS:
            raise ValueError('Use task A or B and seed 42, 7, or 109')
        setup(seed)
        lock = load(HERE / 'results/outer-lock.json')[task]
        self.arm = lock['primary'] if arm is None else arm
        row = lock['arms'][self.arm]
        config = row['config']
        checkpoint = HERE / 'results/checkpoints' / row['checkpoints'][str(seed)]
        if digest(checkpoint) != checkpoint.stem:
            raise RuntimeError('Corrector checkpoint digest mismatch')
        install(task, row)
        model = sealed_model(task,config,seed,checkpoint)
        self._session = Session(task, Native(), model,
                                row.get('writeback', config['writeback']), row.get('skip'))

    def reset(self, initial, dt, first_time=0.0):
        """initial has shape [1, 2, 20, 32, 64]; first_time is the time of frame 1."""
        if not np.isfinite(first_time):
            raise ValueError('Finite first frame time required')
        self._session.reset(torch.as_tensor(initial, dtype=torch.float32, device='cuda'), dt, first_time)

    def predict_block(self):
        """Return independent physical NumPy arrays (native block, issued block)."""
        return tuple(v.cpu().numpy().copy() for v in self._session.predict_block())

    def reveal(self, observed, *, last_frame, observed_through):
        """Supply the just-matured full B block using one-based episode frame and time."""
        self._session.reveal(torch.as_tensor(observed, dtype=torch.float32, device='cuda'),
                             last_frame=last_frame, observed_through=observed_through)
