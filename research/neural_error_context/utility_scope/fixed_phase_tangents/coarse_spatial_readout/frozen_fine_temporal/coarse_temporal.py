"""A matched temporal head for coarse dynamics and fine residuals."""

import torch

from hidden_resolution import block_mean, grow
from temporal_state import FineTemporalState

ARMS = {
    "dynamic_convolution": ("convolution",True),
    "joint_convolution": ("convolution",False),
    "dynamic_state": ("state_one",True),
}


class DynamicCoarseReadout(FineTemporalState):
    def forward(self, query, anchor, scale, mode):
        route,center_coarse=ARMS[mode]
        local,state=self.evolution(query,route)
        first,detail=self.readout(torch.cat((local,state),1)).split(2,dim=1)
        coarse=block_mean(first)
        if center_coarse:
            coarse=coarse-coarse.mean(2,keepdim=True)
        output=coarse+(detail-block_mean(detail))
        return anchor+grow(output,2)*scale,state
