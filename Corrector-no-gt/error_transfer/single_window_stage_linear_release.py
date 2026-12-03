"""Release the aligned linear correction from the original single DiPred trajectory."""
import torch

from flow import CHECKPOINT, sha
from .signed_field_recurrence import UNIT
from .single_window_condition_transport import load_condition
from .single_window_residual import checkpoint
from .single_window_ridge_state import reconstruction
from .single_window_stage_linear import BASE, TAG
from .single_window_stage_observer import trajectory_features


class LinearStageRelease:
    def __init__(self):
        state=torch.load(checkpoint("linear_decoder",0,TAG),map_location="cuda")
        assert (state["arm"],state["backbone"])==("linear_decoder",sha(CHECKPOINT))
        self.weight=state["weight"]
        self.prior=load_condition(BASE)

    def apply(self,common,stages):
        x=torch.cat((common,stages),dim=-1)
        x=x-x.mean(dim=1,keepdim=True)
        return UNIT*reconstruction((x@self.weight)@self.prior.low.T)

    @torch.inference_mode()
    def forecast(self,native,prefix):
        raw,fixed,stages,_=trajectory_features(native,self.prior,prefix)
        return raw+fixed+self.apply(stages["common"],stages["decoder"])
