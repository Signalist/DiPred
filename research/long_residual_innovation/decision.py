"""Source-only model choice with a one-percent simplicity band for non-promoted structures."""
from .core import *

def main():
    lock=json.loads((OUT/'study-lock.json').read_text())
    s=lock['scores']
    # Total additional parameters after native. Historical weights included in composite models.
    base=3042
    sizes={'mean318':base+318,'detach318':base+318,'archived_direct':base+15144,'corr_refit':42080}
    for k in ('free','free_fresh','mean','strong_free'):
        size=json.loads((OUT/f'cost-{k}-42.json').read_text())['parameters']
        sizes[k]=size+base+318+(15144 if k=='strong_free' else 0)
    winner=min(sizes,key=s.get)
    eligible=[k for k in sizes if s[k]<=1.01*s[winner]]
    selected=lock['best_split'] if lock['passed'] else min(eligible,key=lambda k:(sizes[k],s[k]))
    write_json(OUT/'recommendation.json',dict(selected=selected,by_score=lock['selected'],best_non_split=winner,
               source_scores=s,sizes=sizes,within_one_percent=eligible,study_sha=digest(OUT/'study-lock.json')))
if __name__=='__main__':main()
