"""Train the same full decoder to predict future velocity directly under the matched curriculum."""
import argparse

from .full_residual_train import fit
from wake_audit.evaluate import configure

ABSOLUTE_VARIANT = "decoderratetimingprefixmatchedabsolute"


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--resume",action="store_true")
    a=parser.parse_args()
    parameters=argparse.Namespace(seed=a.seed,resume=a.resume,width=32,interaction="independent",
        objective="future",steps=640,validate=160,max_unroll=3,batch=5,architecture="decoder",
        rate_mode="timing",phase_pairs="none",loss_units="prefix",variant=ABSOLUTE_VARIANT)
    # The existing training loop samples the same measured sequences, then supervises
    # the emitted physical velocity. Only FullResidual's additive origin changes here.
    configure("cuda")
    fit(parameters)
