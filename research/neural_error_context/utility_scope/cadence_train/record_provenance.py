"""Lock the frozen physical inference and the exact old and paired cache receipts."""
import json
import os

import torch

from cadence_data import HERE,SCOPE,ROOT,ANCHOR,OLD_NATIVE,WEIGHTS,CHECKPOINT,DIFF,REFS,CACHE,lock,file_hash
from fit_cadence import FIT,VALID
from state_data import PROTOCOL,Native

def record():
    extra=[
        DIFF/"differential_model.py",DIFF/"differential_data.py",DIFF/"history_42_1800.pt",
        SCOPE/"support_match/evidence.py",SCOPE/"history_state/transition.py",SCOPE/"history_state/history.pt",
        SCOPE/"stage_field/stage_data.py",SCOPE/"stage_field/stage_model.py",
        SCOPE/"reverse_review/mix.py",SCOPE/"reverse_review/expanded_ridge.pt",SCOPE/"reverse_review/expanded_logit.pt",
        SCOPE/"reverse_observer/issued.py",SCOPE/"reverse_observer/expanded_ledger.json",
        SCOPE/"reverse_observer/reverse_expanded.pt",SCOPE/"reverse_observer/train_repair.py",
        SCOPE/"reverse_observer/spatial_history_42_1200.pt",SCOPE/"reverse_observer/expanded_hist_affine_42_1200.pt",
        SCOPE/"controls/seven_bank.py",SCOPE/"dynamics/scope_issue.py",
        ROOT/"combination/multi/combine_fforma6.json",SCOPE/"shadow_operator/shadow_data.py",
        ANCHOR,OLD_NATIVE,CHECKPOINT,PROTOCOL,WEIGHTS/"normalization.pt",
        WEIGHTS/"direct_long_42_best.pt",WEIGHTS/"simple_fit_42_best.pt"
    ]
    dependencies={os.path.relpath(str(p),str(ROOT)):file_hash(p) for p in extra}
    dataset={}
    for role in FIT+VALID:
        ident=HERE/f"{role}_identity.json"
        r=json.loads(ident.read_text())
        assert r["refs"]==list(REFS) and r["identity"]==lock(role)
        assert file_hash(CACHE/r["cache"])==r["sha"]
        dataset[role]=dict(receipt=file_hash(ident),identity=r["sha"],windows=r["windows"],denoises=r["new_native_steps"],
                           raw_physical=file_hash(HERE/f"{role}_physical_receipt.csv.gz"))
    native=Native()
    normalization={k:getattr(native,k).flatten().tolist() for k in ("mean","std")}
    (HERE/"provenance.json").write_text(json.dumps(dict(frozen=dependencies,dataset=dataset,torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),native_denoising_schedule=[99,66,33,0],frames=[20,20],
        normalization=normalization,registered_roles=FIT+VALID),indent=2)+"\n")

if __name__=="__main__":
    record()
