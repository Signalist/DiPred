"""Lock all source-only heads and inference code before issuing either modality."""
import hashlib
import json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    weights=json.loads((ROOT/'freeze_settings.json').read_text())['weights']
    families={'direction':('ortho','normalized','q_only','raw','no_risk','history_only'),
              'abstain':('binary','soft','noprefix','sparse'),'issue_risk':('full','no_risk','history_only','x_only')}
    for prefix,arms in families.items():
        for arm in arms:
            for seed in (42,43,44):
                path=f'{prefix}_{arm}_{seed}.pt';weights[path]=sha(ROOT/path)
    extra=['direction_coordinates.py','reference_abstention.py','issue_risk.py','direction_panel.py','issue_risk_panel.py','history_bridge.py','external_data.py','physical_pairs.py','prefix_regime.py','panel_review.py','reference/history_adapt/history.py','reference/history_adapt/readout_parts.py','radius.py']
    path=ROOT/'paired_reservation.json';filelist=json.loads(path.read_text())['records']
    obj=dict(panel='paired',weights=weights,code={f:sha(ROOT/f) for f in extra},reservation_sha256=sha(path),
             counts=dict(Counter(row['domain'] for row in filelist)),
             prior='Fourth settings are development for signed-coordinate and global-risk methods. The same historical-error factor had an independent fourth-wave confirmation. Numerical upstream inclusion unknown. Group by modality and nominal Re, average both origins in the original file. Measured/simulated paired identifiers do not imply phase/time truth agreement. No supervision from any evaluation trajectory.',
             primary='Equal-file physical all-20 MSE by registered geometry/modality. Test full signed orthogonal head against signed one-axis, normalized nonorthogonal, raw and no-q heads; sparse vs smooth convex blend. Global neural reference utility vs matched hindcast-masked and X-only heads, frozen pure historical predictor, simple empirical inverse weighting, released linear, SimpleRes, strong direct and BIV. Original H vs matched H without realized historical errors separately replicated unchanged. Report gains/absolute losses for every group and all seeds, centered dynamics and lag diagnostics.',
             scope='Apply the previously frozen measured triangle diagnostic before seeing Y to split grossly incompatible and other references. Report learned vs masked H by that split also pooled within modality with equal independent-file weight. Alternative cheap variance alarm. Success criterion is a prospective reproducible predictive or mechanism advantage with explicit negative controls and scope; no selection based on this panel. Do not use the diagnostic to choose the forecast after the fact.',
             interaction='Secondary prospective scope test. Inside X compare true eight-step errors of last versus mean at cuts 10 and 12. Split by sign and the previous measured-radius flag. On flagged cases predict learned H will beat matched H without errors, and empirical weighting will be a stronger competitor when last beats mean on X. On unflagged cases test learned H vs empirical. Report all cells with file and origin counts, both modalities, no routing or retuning.',
             distribution='P deterministic, same joint 32 iid noise law for D and T with Q1-Q6, 0.95 pinball and coverage; paired members for flow point as previously. Same-session timing and four actual denoising calls.')
    target=ROOT/'freeze_paired.json';body=json.dumps(obj,indent=2)+'\n'
    if target.exists() and target.read_text()!=body:raise ValueError('Registration already exists with other identities')
    target.write_text(body);print(obj['counts'])

if __name__=='__main__':main()
