"""Controls for support values, and equal architecture with a shared history center."""
import torch

from differential_model import ARMS as BASE_ARMS,DefectField
from differential_data import minibatch

ANCHOR_ARMS=("history_anchor","history_anchor_withdrawal")
EXTRA_ARMS=("no_error",)+ANCHOR_ARMS
ALL_ARMS=BASE_ARMS+EXTRA_ARMS

class MaskedField(DefectField):
    def __init__(self):
        super().__init__("potential")
        self.arm="no_error"

    def forward(self,hist,support,issue,center,scale,details=False):
        issue_keys,observed_errors=support.split(6,dim=3)
        masked=torch.cat((issue_keys,torch.zeros_like(observed_errors)),3)
        return super().forward(hist,masked,issue,center,scale,details=details)


def field(arm):
    if arm=="no_error":
        return MaskedField()
    if arm in ANCHOR_ARMS:
        m=DefectField("potential")
        m.arm=arm
        return m
    return DefectField(arm)


def features(data, selection, arm, withdrawal=None):
    (hist,mem,query,center,scale),target=minibatch(data,selection,arm)
    if arm in ANCHOR_ARMS:
        center=data["history"][selection].cuda(non_blocking=True).float()
        if withdrawal is not None:
            history=data["history_issue"][selection].cuda(non_blocking=True).float()
            mask=torch.as_tensor(withdrawal,device=query.device)
            query=torch.where(mask[:,None,None,None,None],history,query)
    return (hist,mem,query,center,scale),target
