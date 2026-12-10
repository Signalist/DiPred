"""No-backbone issue of the actual matched history-only readouts."""
import torch
from issue_credit import LocalIssue
from local_credit_model import FastCombination,FixedHistory,tiles,perpendicular,features
from scope_issue import HistoryBank

class HistoryLocalIssue(LocalIssue):
    def __init__(self,kinds=('history4','extra1','extra4'),modes=('signed',),seeds=(42,)):
        if not set(kinds)<=set(('history4','extra1','extra4')):raise ValueError('History-only inputs')
        super().__init__(kinds,modes,seeds);self.prior=FastCombination();self.history=FixedHistory();self.hist_bank=HistoryBank()
    @torch.inference_mode()
    def __call__(self,x):
        # Six-tree weights select the six legal history features and X context.
        pred=self.prior(x,x,x,['fforma6','empirical','level_ar','increment_ar','H','drift'])
        bank=self.hist_bank(x);hist=self.history.from_bank(x,bank);ff=pred['fforma6'];T,S=bank[:,:,2],bank[:,:,5]
        zero=torch.zeros_like(ff)
        cols=[hist-ff,pred['empirical']-ff,T-ff,pred['level_ar']-ff,*[zero]*4,pred['increment_ar']-ff,pred['H']-ff,S-ff,pred['drift']-ff,zero,zero]
        p=perpendicular(tiles(torch.stack(cols,1),'local'))
        return self.from_local(ff,p,features(x,ff,p))[0]
