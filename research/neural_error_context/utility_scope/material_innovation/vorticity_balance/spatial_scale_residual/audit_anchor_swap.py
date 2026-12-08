"""Interchange two real issued add-back anchors without changing a learned velocity action."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_free_increments import diagnostics
from data_band import MatchedWindows
from density_model import prepare
from fit_dictionary import BASIS, COVERAGE, EXPERTS, batches
from fit_horizon_state import save_receipt, verify
from fit_measured_scope import with_columns
from fit_medium_transfer import records
from fit_pairs import AUX, auxiliary
from fit_scale_readout import ANCHOR_LABEL, OUT as FIT, ROOT, STEPS, restore
from hidden_cache import HiddenArchive
from issue_direction_panel import TAG
from physical_scores import fit_scores
from ridge_data import FOLDS
from scale_readout import inputs, predict
from score_actual_transfer import anchor_parity
from score_components import checked
from score_external import GZIP
from train_prefix import configure

OUT = ROOT/'anchor_swap'
SEEDS = (42,7,109)
INVERSE = 'frozen_inverse_mse'


@torch.inference_mode()
def run():
    # Frozen directions continue to be learned only around p. This is a counterfactual add-back evaluation.
    studies = {seed:verify(FIT/str(seed)) for seed in SEEDS}
    bank, archive = MatchedWindows(), HiddenArchive()
    coverage,basis,experts,aux = map(verify,(COVERAGE,BASIS,EXPERTS,AUX))
    raw, terms = [], []
    for fold in range(len(FOLDS)):
        _,_,_,panels = batches(bank,archive,fold,coverage,basis,experts)
        panel,item,p = next(q for q in panels if q[0].scope==TAG)
        q = item.base.fine.data.centers[:,0]
        x = panel.data['x']
        rates = x.new_tensor(panel.data['rows'].rate.to_numpy())
        prepared = prepare(item,p,x,auxiliary(fold,aux))
        encoded = inputs(x,p,panel.data['refs']['native'],rates,prepared.pair)
        for seed in SEEDS:
            root = FIT/str(seed)/str(fold)/'native_signed'
            assert sha_file(root/'receipt.json')==studies[seed]['fits'][f'{fold}/native_signed']
            records(raw,panel,fold,ANCHOR_LABEL,0,seed,p.cpu())
            records(raw,panel,fold,INVERSE,0,seed,q.cpu())
            for step in STEPS:
                current = restore(root,step)
                _,action = predict(current,encoded,'native_signed')
                delta = action.double()
                for name, anchor in (('at_learned_anchor',p),('at_inverse_anchor',q)):
                    update = anchor+action
                    records(raw,panel,fold,name,step,seed,update.cpu())
                    diagnostics(terms,panel,name,fold,panel.data['y'].double()-anchor.double(),delta)
                    terms[-1] = terms[-1].assign(seed=seed,checkpoint=step)
                difference = terms[-1].twice_alignment - terms[-2].twice_alignment
                correction = (2*(p.double()-q.double())*delta).mean((1,3,4)).flatten().cpu().numpy()
                np.testing.assert_allclose(difference,correction,rtol=1e-9,atol=1e-12)
        print(f'Fold {fold}: same learned action replayed at both original issued anchors.',flush=True)
    physical = with_columns(pd.DataFrame(raw))
    old = checked(EXPERTS,'physical_leads.csv.gz').query('scope=="measured_original"')
    anchor_parity(physical[physical.seed.eq(42)],old,INVERSE,'frozen')
    anchor_parity(physical[physical.seed.eq(42)],old[old.checkpoint.eq(480)],ANCHOR_LABEL,'expert_aligned')
    pairs = [('at_inverse_anchor',INVERSE),('at_inverse_anchor',ANCHOR_LABEL),('at_learned_anchor',ANCHOR_LABEL),
             ('at_inverse_anchor','at_learned_anchor')]
    results = fit_scores(physical,pairs,STEPS)
    OUT.mkdir(exist_ok=True)
    physical.to_csv(OUT/'physical_leads.csv.gz',index=False,compression=GZIP)
    pd.concat(terms).to_csv(OUT/'same_action.csv.gz',index=False,compression=GZIP)
    results.to_csv(OUT/'paired.csv',index=False)
    save_receipt(OUT,'receipt.json',code=sha_file(__file__),fits={str(s):sha_file(FIT/str(s)/'receipt.json') for s in SEEDS},
                 experts=sha_file(EXPERTS/'receipt.json'),diagnostic=True,windows=64,originals=16,
                 new_native_denoises=0,new_confirmation_opened=0)
    print(results.query('view=="full" and metric=="mse" and rate==0')[[
        'arm','reference','checkpoint','effect_pct','group_lo','group_hi']].round(6).to_string(index=False),flush=True)


if __name__=='__main__':
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
