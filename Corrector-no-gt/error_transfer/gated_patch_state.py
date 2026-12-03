"""Evolve signed residual coefficients and a spatial hidden state with a gated transition."""
import json

import torch
from torch import nn
from torch.nn import functional as F

from research.corrector_simple_baseline.model import SimpleCorrector
from .full_residual import draw
from .patch_coefficient_state import RANK,SIZE,patches,project,unpatch
from .signed_field_recurrence import UNIT
from .source_patch_chart import SOURCE_ASSET

STATE = 8
ARMS = ("spatial","point","instant","wide_simple")


class GatedTransition(nn.Module):
    """Give one channel group an explicit distinction between present and carried inputs."""

    def __init__(self):
        super().__init__()
        self.gates = nn.Conv2d(2*STATE,2*STATE,3,padding=1)
        self.proposal = nn.Conv2d(2*STATE,STATE,3,padding=1)
        mask = torch.ones(1,1,3,3)
        mask[:,:,1,1] = 0.
        self.register_buffer("offsite",mask)
        with torch.no_grad():
            self.proposal.weight[:RANK].zero_()
            self.proposal.bias[:RANK].zero_()

    def apply_transition(self, module, current, previous, own_neighbor):
        if own_neighbor is None:
            return module(torch.cat((current,previous),1))
        current_kernel,prior_kernel = module.weight.split(STATE,dim=1)
        weights = torch.cat((current_kernel,prior_kernel*self.offsite),1)
        observed = F.conv2d(torch.cat((current,own_neighbor),1),weights,module.bias,padding=1)
        center = F.conv2d(previous,prior_kernel[:,:,1:2,1:2])
        return observed+center

    def forward(self,current,previous,mode):
        if mode == "instant":
            previous = current
        neighbor = current if mode == "point" else None
        keep, reset = self.apply_transition(self.gates,current,previous,neighbor).sigmoid().chunk(2,1)
        # In the point control a destination's neighboring context must depend
        # only on current input, including the gate applied to that context.
        if mode == "point":
            current_reset = self.gates(torch.cat((current,current),1)).sigmoid()[:,STATE:]
            neighbor = current_reset*current
        candidate = self.apply_transition(self.proposal,current,reset*previous,neighbor).tanh()
        return keep*previous+(1.-keep)*candidate


class GatedPatchState(nn.Module):
    def __init__(self,arm):
        super().__init__()
        if arm not in ARMS or arm=="wide_simple":
            raise ValueError(arm)
        self.arm = arm
        self.encoder = nn.Sequential(nn.Conv3d(4,8,3,padding=1),nn.SiLU(),
                                     nn.Conv3d(8,7,3,padding=1),nn.SiLU())
        self.seed = nn.Conv2d(28,STATE,1)
        self.cell = GatedTransition()
        self.complement = nn.Conv2d(7,2,3,padding=1)
        chart=json.loads(SOURCE_ASSET.read_text())["source_bases"]["physical_residual"]
        q=torch.as_tensor(chart,dtype=torch.float32)
        torch.testing.assert_close(q.T@q,torch.eye(RANK),rtol=1.e-5,atol=1.e-6)
        self.register_buffer("basis",q)
        with torch.no_grad():
            self.seed.weight[:RANK].zero_()
            self.seed.bias[:RANK].zero_()
            self.complement.weight.zero_()
            self.complement.bias.zero_()

    def coefficient_sequence(self, drivers, mode, perturbation=None):
        state = drivers[:,0]
        if perturbation is not None:
            state = state+perturbation
        frames = [state[:,:RANK]]
        for current in drivers[:,1:].unbind(dim=1):
            state = self.cell(current,state,mode)
            frames.append(state[:,:RANK])
        return torch.stack(frames,dim=1)

    def parts(self,history,raw,mode=None):
        n,_,frames,height,width = history.shape
        hidden = self.encoder(torch.cat((history,raw),1).contiguous(memory_format=torch.channels_last_3d))
        flat = hidden.transpose(1,2).reshape(n*frames,7,height,width)
        low = F.pixel_unshuffle(F.avg_pool2d(flat,2),2)
        drivers = self.seed(low).reshape(n,frames,STATE,height//SIZE,width//SIZE)
        coeffs = self.coefficient_sequence(drivers,mode or self.arm)
        q=self.basis
        detail=patches(self.complement(flat)).flatten(2)
        complement=detail-q@project(q,detail)
        reconstructed=(q@coeffs.flatten(-2)).flatten(0,1)+complement
        field=unpatch(reconstructed.reshape(n*frames,32,height//SIZE,width//SIZE))
        return field.reshape(n,frames,2,height,width).transpose(1,2),coeffs,drivers

    def prepare(self,prefix):
        return None

    def issue(self,native,context,history,t):
        raw=draw(native,history)
        h,b=((x-native.mean)/native.std for x in (history,raw))
        residual,_,_=self.parts(h,b)
        return raw,UNIT*residual,torch.zeros_like(raw)


class WideSimple(nn.Module):
    """Keep the original three-layer architecture and both legal inputs."""
    def __init__(self):
        super().__init__()
        self.corrector=SimpleCorrector()
        self.corrector.net=nn.Sequential(nn.Conv3d(4,13,3,padding=1),nn.SiLU(),
                                         nn.Conv3d(13,12,3,padding=1),nn.SiLU(),
                                         nn.Conv3d(12,2,3,padding=1))
        nn.init.zeros_(self.corrector.net[-1].weight)
        nn.init.zeros_(self.corrector.net[-1].bias)

    def prepare(self,prefix):
        return None

    def issue(self,native,context,history,t):
        raw=draw(native,history)
        h,b=((x-native.mean)/native.std for x in (history,raw))
        return raw,UNIT*self.corrector(h,b),torch.zeros_like(raw)


def build(arm):
    return WideSimple() if arm=="wide_simple" else GatedPatchState(arm)
