"""Public point-forecast interface with supervised, one-block-delayed updates."""
import torch
from research.structured_residual.core import Native
from .stream import Stream
from .data import OUT,DEVICE,read_json


class OnlinePredictor:
    def __init__(self,arm="DY-M1",seed=42,adapt=True):
        choice=read_json(OUT/"choice.json")
        self.backbone=Native(device=DEVICE)
        self.stream=Stream(arm,seed,choice["steps"] if adapt and arm!="Native" else 0,choice["lr"])
        self.history=None

    def reset(self,observations):
        if observations.shape!=(1,2,20,32,64):
            raise ValueError("expected one measured 20-frame history")
        self.stream.reset()
        self.history=observations.to(DEVICE).detach().clone()

    @torch.no_grad()
    def predict(self):
        if self.history is None or self.stream.pending is not None:
            raise RuntimeError("supply initial history or reveal the outstanding forecast")
        b=self.backbone(self.history)
        d,z=self.stream.predict(self.history,b)
        return b,d,z

    def reveal(self,observations):
        y=observations.to(DEVICE)
        self.stream.reveal(y)
        self.history=y.detach().clone()
