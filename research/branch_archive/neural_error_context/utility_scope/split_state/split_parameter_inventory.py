"""Count trainable and frozen neural parameters in the actual Native entry path."""

from pathlib import Path

import torch
from torch import nn

from audit_coverage import write
from episode_data import Support
from fit_dynamic import setup
from fit_phase import trusted
from fit_training_clock import ORDER, OUT as CLOCK
from history_basis import XOnlyCenter
from kinematics_data import digest
from revision_data import ReferenceIssue
from split_field_net import StateCorrector
from split_state_data import FROZEN, PRIOR

HERE=Path(__file__).resolve().parent


def count(obj,seen,params):
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if isinstance(obj,nn.Module):
        n=0
        for p in obj.parameters():
            if id(p) not in params:
                n+=p.numel()
                params.add(id(p))
        return n
    if isinstance(obj,dict):
        return sum(count(v,seen,params) for v in obj.values())
    if isinstance(obj,(list,tuple)):
        return sum(count(v,seen,params) for v in obj)
    if isinstance(obj,(torch.Tensor,str,Path,type)):
        return 0
    if hasattr(obj,"__dict__") and not callable(getattr(obj,"__code__",None)):
        return sum(count(v,seen,params) for v in vars(obj).values())
    return 0


def main():
    probe=ReferenceIssue()
    history=XOnlyCenter()
    support=Support()
    n=sum(p.numel() for p in probe.native.native.net.parameters())
    seen,params=set(),set()
    components={k:count(v,seen,params) for k,v in dict(native_reference_wrapper=probe,
                                                     separate_history_issue=history,observed_support_issue=support).items()}
    clock=trusted(CLOCK/str(FROZEN)/ORDER[2],"step480.pt")["parameters"]
    root=PRIOR/str(FROZEN)/"deployment"
    prior_heads={k:trusted(root/k,"step480.pt")["parameters"] for k in ("scalar_mix","native_free","observation_only")}
    # The other two frozen sibling heads use the same StateReader parameterization.
    from fit_history_action import OUT as HISTORY
    from fit_blend import OUT as BLEND
    prior_heads["history_endpoint"]=trusted(HISTORY/str(FROZEN)/"deployment"/"fit","step480.pt")["parameters"]
    prior_heads["native_conditioned_endpoint"]=trusted(BLEND/str(FROZEN)/"deployment"/"signed","step480.pt")["parameters"]
    new=sum(p.numel() for p in StateCorrector().parameters())
    active_frozen=sum(prior_heads.values())+clock
    report=dict(new_trainable_parameters=new,raw_dipred_parameters=n,frozen_neural_wrappers=components,
                frozen_clock_head=clock,frozen_composition_heads=prior_heads,composition_and_state=new+active_frozen,
                total_neural_parameters_in_loaded_inference_path=new+active_frozen+sum(components.values()),
                runtime_duplicate_modules_counted=True,coefficient_arrays_and_buffers_excluded=True,
                code=digest(Path(__file__)),new_native_denoises=0,new_confirmation_opened=0)
    write(HERE/"parameter_inventory.json",report)
    print(report,flush=True)


if __name__=="__main__":
    setup()
    main()
