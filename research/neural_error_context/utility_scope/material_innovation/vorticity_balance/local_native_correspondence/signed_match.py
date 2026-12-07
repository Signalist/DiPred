"""Read similar and opposing signed evidence without increasing state width."""
import torch
from torch.nn import functional as F

from episode_model import matched_mismatch
from local_match import Matcher, WIDTH, affinity, local_bank, sites

MODES=("signed_patch","signed_uniform","signed_wrong_values","signed_absolute")


class SignedMatcher(Matcher):
    def retrieve(self,query,support,error,arm,visible=None):
        z=self.geometry(query)
        if visible is not None:
            z=z+self.clock(visible)
        q=F.layer_norm(sites(z),(WIDTH,))
        k=F.layer_norm(local_bank(self.geometry(support)),(WIDTH,)).flatten(3,4)
        if arm=="signed_wrong_values":
            error=matched_mismatch(error)
        elif arm=="signed_absolute":
            error=error.abs()
        features=self.content(torch.cat((support,error.asinh()),dim=1))
        v=local_bank(torch.cat((features,error),dim=1)).flatten(3,4)
        affinity_score=affinity(q,k,"patch_match")*self.scale.exp()
        prior=(self.lag[:support.shape[2],None]+self.offset[None,:]).flatten()
        match=(prior+affinity_score).softmax(-1)
        opposite=prior.softmax(-1) if arm=="signed_uniform" else (prior-affinity_score).softmax(-1)
        average=torch.einsum("nhwtk,nhwkd->ndthw",match,v[...,:5])
        difference=torch.einsum("nhwtk,nhwkd->ndthw",match-opposite,v[...,5:])
        return q,torch.cat((average,difference),dim=1),match
