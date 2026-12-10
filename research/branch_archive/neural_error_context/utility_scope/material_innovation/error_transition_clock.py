"""Keep only staged pairs with numerically identical shared verification fields."""

import numpy as np
import torch

from episode_data import Support
from frozen_inputs import load_registered
from history_basis import XOnlyCenter
from readout_data import VALID
from state_age import align


def load_align():
    pool,index,receipt=load_registered(VALID,XOnlyCenter(),Support())
    flag = index.domain.isin(("numerical_controlled_cylinder","numerical_cylinder"))&index.role.eq("sim_validation")
    include=np.flatnonzero(flag)
    subset={key:pool[key][include] for key in ("x","y")}
    i,j,y=align(index.iloc[include].reset_index(drop=True),subset)
    assert torch.equal(subset["y"][i["index"].to_numpy(),:,1::2],subset["y"][j["index"].to_numpy(),:,:10])
    return i,j,y,receipt
