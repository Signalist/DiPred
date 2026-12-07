"""Paired trajectory intervals for the primary point contrasts and the six fixed risk tasks."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from registry import ROOT
from scores import QUERIES
from summarize import OUT
c=pd.read_csv(OUT/'point_contrasts.csv')
d=pd.read_csv(OUT/'prob_contrasts.csv.gz')
fig,ax=plt.subplots(1,2,figsize=(11,4.4),constrained_layout=True)
arms=c[(c.arm=='affine_signed')&(c.domain=='all')&(c.cohort=='registered')]
roles=['validation','outer','fresh','old_panel']
for off,(ref,label,col) in enumerate([('affine','vs. frozen affine','#23758a'),('affine_mask','vs. masked refit','#a75431')]):
    t=arms[arms.ref==ref].set_index('role').loc[roles]
    ax[0].errorbar(t.gain,[v+(off-.5)*.14 for v in range(4)],xerr=[t.gain-t.lo,t.hi-t.gain],
                   fmt='o',color=col,ms=5,capsize=3,label=label)
ax[0].set_yticks(range(4),['Source selection','Held Re','Additional cylinders','Historical panel'])
ax[0].set_title('Signed prefix errors in the point head')
ax[0].set_xlabel('Reduction in full-field MSE (%)')
ax[0].legend(loc='lower right',fontsize=8)
t=d[(d.role=='fresh')&(d.domain=='all')&(d.cohort=='registered')&(d.arm=='center_fullcorr')&(d.ref=='center_sep')].set_index('query').loc[list(QUERIES)]
ax[1].errorbar(t.gain,range(6),xerr=[t.gain-t.lo,t.hi-t.gain],fmt='o',color='#574c87',ms=5,capsize=3)
ax[1].set_yticks(range(6),['Early upstream u','Late central u','Late downstream u','Early upstream v','Late u difference','Late v maximum'])
ax[1].set_title('Full vs. separable covariance on extra cylinders')
ax[1].set_xlabel('Reduction in query CRPS (%)')
for a in ax:
    a.invert_yaxis()
    a.axvline(0,color='#777',lw=1,ls='--')
    a.spines[['top','right']].set_visible(False)
fig.savefig(OUT/'paired_results.png',dpi=175)
plt.close(fig)
