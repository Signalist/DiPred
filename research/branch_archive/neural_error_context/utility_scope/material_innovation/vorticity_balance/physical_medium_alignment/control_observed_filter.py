"""Compare auxiliary predictions after filtering only their observed inputs."""

import numpy as np
import pandas as pd
import torch

from acquire_poitiers import sha_file
from audit_directions import support
from data_band import MatchedWindows
from episode_model import coarse
from fit_horizon_state import save_receipt, verify
from fit_pairs import AUX, auxiliary
from observed_pairs import TARGETS
from physical_fields import BANDS, KEYS, ROOT, SCOPES, geometry, lowpass, masks
from ridge_data import FOLDS
from train_prefix import configure

OUT=ROOT/'auxiliary_filter'


@torch.inference_mode()
def run():
    coordinates,_,binding=geometry()
    source=MatchedWindows()
    aux=verify(AUX)
    results=[]
    for fold in range(len(FOLDS)):
        _,_,panels,*_=source.fold(fold)
        network=auxiliary(fold,aux)['forward']
        for sample in panels:
            if sample.scope not in SCOPES:
                continue
            x=sample.data['x']
            rows=sample.data['rows'].assign(fold=fold)[KEYS].merge(coordinates[sample.scope],on=KEYS,
                                                                  validate='one_to_one')
            assert rows[KEYS].equals(sample.data['rows'].assign(fold=fold)[KEYS].reset_index(drop=True))
            cadence=x.new_tensor(rows.rate.to_numpy())
            band=masks(rows,x.double())
            smooth=lowpass(x.double(),band[BANDS[0]]|band[BANDS[1]]).float()
            err,motion=support(x,cadence,network)
            filtered,_=support(smooth,cadence,network)
            # Correct the response residual to reference the same original observed targets.
            original_target,filtered_target=(coarse(v)[:,:,TARGETS] for v in (x,smooth))
            errors={'raw_inputs':err,'blurred_inputs_same_target':filtered + (original_target-filtered_target),
                    'blurred_self_target':filtered,'persistence':err+motion}
            for arm,val in errors.items():
                scored=val.double().square().mean((1,3,4)).cpu().numpy()
                for j,index in enumerate(TARGETS):
                    results.append(rows[KEYS].assign(scope=sample.scope, arm=arm, observed_index=index,
                                                    mse=scored[:,j], horizon_s=.04))
    result=pd.concat(results,ignore_index=True)
    idx=['scope',*KEYS,'observed_index']
    assert not result.duplicated([*idx,'arm']).any() and result.groupby(idx).arm.nunique().eq(4).all()
    grouped=result.groupby(['scope','rate','file','arm']).mse.mean().groupby(level=['scope','rate','arm']).mean()
    s=grouped.unstack('arm')
    s['input_filter_gain_pct']=100*(1-s.blurred_inputs_same_target/s.raw_inputs)
    s['both_filtered_gain_pct']=100*(1-s.blurred_self_target/s.raw_inputs)
    OUT.mkdir(exist_ok=True)
    result.to_csv(OUT/'observed_scores.csv',index=False)
    s.to_csv(OUT/'summary.csv')
    save_receipt(OUT,'receipt.json',code=sha_file(__file__),coordinates=binding,aux=sha_file(AUX/'receipt.json'),
                 supervision='observed targets within X',last_observed_target_index=max(TARGETS),
                 new_native_denoises=0,new_confirmation_opened=0)
    print(s.round(8).to_string(),flush=True)


if __name__=='__main__':
    configure()
    torch.backends.cuda.matmul.allow_tf32=False
    run()
