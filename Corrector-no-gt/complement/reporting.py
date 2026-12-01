"""Render the fixed comparisons, mechanism checks and cost measurements for the study report."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import ROOT,OUT
from .seal import verify

LABEL={'station_middle':'静止实测，同一记录的新时段','paired_sim':'静止数值，配对的新轨迹','forced_test':'受迫实测，来源匹配','forced_transfer':'相同受迫文件，静止来源直接迁移'}
PERIOD=['1–20','21–80','81–160','161–200','1–200','361–400','1–400','761–800','1–800','1161–1200','1–1200']
ORDER=['station_middle','paired_sim','forced_test','forced_transfer']
def markdown(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+'\n'.join('| '+' | '.join(str(v) for v in row)+' |' for row in rows)
def fmt(v):
    return f'{v:+.2f}%'
def ci(r):
    return f'{r.gain:+.2f}% [{r.low:+.2f}, {r.high:+.2f}]'
def render():
    cfg=verify();comp=pd.read_csv(OUT/'comparisons.csv.gz')
    scores=pd.read_csv(OUT/'by_re.csv.gz');cond=pd.read_csv(OUT/'trajectory_scores.csv.gz')
    raw=pd.read_csv(OUT/'plane_by_trajectory.csv.gz')
    energy=pd.read_csv(OUT/'equal_energy_by_trajectory.csv.gz')
    forks=pd.read_csv(OUT/'decision_summary.csv');reliability=pd.read_csv(OUT/'reliability_summary.csv')
    def record(tag,kind,span,arm,other):
        sel=comp[(comp.tag==tag)&(comp.kind==kind)&(comp.period==span)&(comp.arm==arm)&(comp.against==other)]
        if len(sel)!=1:raise RuntimeError((tag,kind,span,arm,other))
        return sel.iloc[0]
    def gain(tag,kind,span,arm,other):
        return '同一策略' if arm==other else fmt(record(tag,kind,span,arm,other).gain)
    main='pod_compact_ordered'
    overview=[];strong=[];selected=[];dyn=[];val=[];cgate=[];geo=[];budget=[]
    for tag in ORDER:
        domain=cfg['cohorts'][tag]['reference'];pick=cfg['source_selection'][domain][0]
        for span in ('1–200','161–200'):
            r=record(tag,domain,span,main,'smooth')
            overview.append([LABEL[tag],span,f'{r.mse:.6g}',gain(tag,domain,span,main,'native'),gain(tag,domain,span,main,'reference'),
                             ci(r),f'{r.wins}/{r.n}'])
            strong.append([LABEL[tag],span]+[gain(tag,domain,span,main,k) for k in ('widesmooth','pod_compact_observed','pod_compact_unordered','opod_compact_ordered','open','legacy')])
            selected.append([LABEL[tag],span,pick]+[gain(tag,domain,span,pick,k) for k in ('native','reference','smooth','widesmooth','open','opod_compact_ordered')])
            dyn.append([LABEL[tag],span]+[gain(tag,domain,span,main,k) for k in ('pod_compact_reverse','pod_compact_frozen','pod_compact_forget','pod_meanfield','withinshuffle','reset')])
            cgate.append([LABEL[tag],span]+[gain(tag,domain,span,'refit_state',k) for k in ('refit_fixed','refit_lead','legacy','widehard','widesmooth')])
        s=forks[(forks.panel==tag+'_'+domain)&(forks.horizon==100)]
        for rule in ('off','lead','state','current','support','oracle'):
            v=s[s.rule==rule].iloc[0]
            val.append([LABEL[tag],rule,fmt(v.gain_over_off),f'{v.regret:.3g}',f'{100*v.accepted:.1f}%',f'{100*v.false_accept:.1f}%',f'{100*v.false_refuse:.1f}%'])
        for span in ('1–200','161–200','761–800'):
            part=raw[(raw.tag==tag)&(raw.kind==domain)&(raw.period==span)]
            parts=part.groupby(['arm','plane','re','file'])[['angle','radius','outside','cos']].mean().groupby(level=['arm','plane','re']).mean().groupby(level=['arm','plane']).mean()
            sub=scores[(scores.tag==tag)&(scores.kind==domain)&(scores.period==span)].groupby('arm').mean(numeric_only=True)
            b=sub.loc['smooth'];m=sub.loc[main];g0=parts.loc['smooth'];g1=parts.loc[main]
            angles=[100*(g0.loc[p,'angle']-g1.loc[p,'angle'])/b.mse for p in ('nearest','alternate','global')]
            geo.append([LABEL[tag],span,f'{100*(b.mean_mse-m.mean_mse)/b.mse:+.2f}',f'{100*(b.fluct_mse-m.fluct_mse)/b.mse:+.2f}',
                        '/'.join(f'{v:+.2f}' for v in angles),f'{100*(g0.loc["nearest","radius"]-g1.loc["nearest","radius"])/b.mse:+.2f}',
                        f'{100*(g0.loc["nearest","outside"]-g1.loc["nearest","outside"])/b.mse:+.2f}'])
    for d in ('station','forced'):
        a=json.loads((OUT/f'cost_{d}.json').read_text())
        for arm in ('oscillator','native','reference','hard','smooth','widesmooth','legacy','oldopen',main,'opod_compact_ordered'):
            w=[v for v in a['rows'] if v['arm']==arm and v['batch']==1]
            if not w:continue
            w=sorted(w,key=lambda v:v['H']);calls=json.loads((ROOT/'weights'/f'{d}_handoff.json').read_text())
            wide=json.loads((ROOT/'weights'/f'wide_{d}.json').read_text())
            n=0 if arm in ('reference','oscillator') else (60 if arm in ('native','legacy','oldopen') else sum(wide['smooth'] if arm=='widesmooth' else calls['hard' if arm=='hard' else 'smooth']))
            budget.append([d,arm,n,round(w[0]['bytes']/1e6,2),round(np.median(w[0]['seconds'])*1000,1),round(np.median(w[-1]['seconds'])*1000,1)])
    long=[]
    for tag in ORDER:
        d=cfg['cohorts'][tag]['reference']
        for against in ('smooth','reference','opod_compact_ordered','widesmooth'):
            long.append([LABEL[tag],against]+[gain(tag,d,s,main,against) for s in ('1–20','21–80','81–160','161–200','1–400','361–400','1–800','761–800','1–1200','1161–1200')])
    per=[]
    for span in ('1–200','161–200'):
        a=scores[(scores.tag=='forced_test')&(scores.kind=='forced')&(scores.period==span)].pivot(index='re',columns='arm',values='mse')
        for re,b in a.iterrows():per.append([int(re),span,*[fmt(100*(1-b[main]/b[k])) for k in ('native','reference','smooth','widesmooth','pod_compact_unordered','opod_compact_ordered')]])
    cross=[]
    for tag in ('station_middle','paired_sim'):
        for k in ('airfoil','dipred'):
            for span in ('1–200','161–200'):
                for arm in (main,'ownpod_compact_ordered'):
                    cross.append([LABEL[tag],k,span,'冻结移植' if arm==main else 'NACA 来源重拟合']+[gain(tag,k,span,arm,other) for other in ('native','reference','smooth','open','own_open','ownopod_compact_ordered')])
    reli=[]
    for tag in ORDER:
        d=cfg['cohorts'][tag]['reference'];s=reliability[reliability.panel==tag+'_'+d]
        for period in ('mean200','tail200','tail800'):
            row=s[s.period==period].iloc[0]
            reli.append([LABEL[tag],period,round(row.rank_corr_file_starts_descriptive,2),fmt(100*(1-row.risk_mse/row.constant_mse)),f'{100*row.accuracy:.1f}%'])
    numeric=[]
    group=energy.groupby(['tag','kind','probe','period','re','file'])[['plus','minus','energy','valid','mean_gap','energy_gap']].mean().groupby(level=['tag','kind','probe','period','re']).mean()
    for tag in ORDER:
        d=cfg['cohorts'][tag]['reference']
        for p in ('probes','pod_probes'):
            sub=group.loc[tag,d,p,'161–200']
            numeric.append([LABEL[tag],p,fmt(100*(1-sub.plus.mean()/sub.minus.mean())),fmt(100*(1-sub.plus.mean()/sub.energy.mean())),
                            f'{100*sub.valid.mean():.1f}%',f'{sub.mean_gap.max():.1e}',f'{sub.energy_gap.max():.1e}'])
    return dict(overview=markdown(['队列','帧','紧凑方法 MSE','对原生','对参考','对同预算平滑交接，97.5% 区间','受益 Re'],overview),
                strong=markdown(['队列','帧','对宽预算交接','对只用前缀','对同容量无序','对同预算重训开环','对标量开环','对原门控/跟随策略'],strong),
                selected=markdown(['队列','帧','源选择','对原生','对参考','对短交接','对宽交接','对标量开环','对开环短预览'],selected),
                long=markdown(['队列','对照','1–20','21–80','81–160','161–200','1–400','361–400','1–800','761–800','1–1200','1161–1200'],long),
                per=markdown(['Re','帧','对主干','对参考','对短交接','对宽交接','对无序','对重训开环'],per),
                cross=markdown(['队列','主干','帧','适配','对原生','对参考','对平滑交接','对冻结标量开环','对来源标量开环','对来源短预览开环'],cross),
                budget=markdown(['来源','方法','1200 帧调用','权重 MB','200 帧 ms','1200 帧 ms'],budget),
                dyn=markdown(['队列','帧','对输入倒序','对未来修正固定','对记忆遗忘','对完整读出仅输出块均值','对交接时打乱顺序','对逐窗重置参考'],dyn),
                geo=markdown(['队列','帧','块均值','块内波动','角度 最近/替代/全局','半径 最近','平面外 最近'],geo),
                gate=markdown(['队列','帧','对固定','对提前量','对原策略','对宽硬交接','对宽平滑交接'],cgate),
                value=markdown(['队列','分叉规则','相对禁用的收益','相对离线最佳的 MSE 遗憾','开启','错误开启/全部','错误拒绝/全部'],val),
                numeric=markdown(['队列','探针','对反号','对匹配能量','有效率','组平均均值差最大','组平均能量差最大'],numeric),
                reli=markdown(['队列','时域','秩相关','对源常数的 log 风险 MSE 改善','高低风险准确率'],reli))

def plot():
    df=pd.read_csv(OUT/'by_re.csv.gz')
    fig,axs=plt.subplots(1,3,figsize=(13,4.1),constrained_layout=True)
    names={'station_middle':'Stationary PIV\nnew time segment','paired_sim':'Paired\nsimulation','forced_test':'Forced PIV\nmatched source','forced_transfer':'Forced PIV\nstationary source'}
    for pos,(span,title) in enumerate([('1–200','First 200 frames'),('161–200','Frames 161–200')]):
        ax=axs[pos]
        for j,tag in enumerate(ORDER):
            d='forced' if tag=='forced_test' else 'station'
            p=df.query('tag==@tag and kind==@d and period==@span').pivot(index='re',columns='arm',values='mse')
            v=100*(1-p.pod_compact_ordered/p.smooth);eff=100*(1-p.pod_compact_ordered.mean()/p.smooth.mean())
            ax.scatter(j+np.linspace(-.12,.12,len(v)),v,alpha=.55,s=15,color='#277297');ax.scatter(j,eff,marker='D',color='#ae422c',s=32)
        ax.axhline(0,color='.3',lw=.8);ax.set_xticks(np.arange(4));ax.set_xticklabels([names[k] for k in ORDER],fontsize=8);ax.set_title(title)
    axs[0].set_ylabel('MSE reduction vs matched handoff (%)')
    ax=axs[2]
    for d,color in [('station','#277297'),('forced','#ae422c')]:
        cfg=json.loads((OUT/f'cost_{d}.json').read_text())
        for k,m in [('native','s'),('legacy','^'),('smooth','o'),('pod_compact_ordered','D')]:
            v=next(r for r in cfg['rows'] if r['arm']==k and r['H']==1200 and r['batch']==1)
            x=['native','legacy','smooth','pod_compact_ordered'].index(k)
            ax.scatter(x+(.1 if d=='forced' else -.1),1000*np.median(v['seconds']),color=color,marker=m,label=d if k=='native' else None)
    ax.set_xticks(range(4));ax.set_xticklabels(['Native','Follow-up\npolicy','Handoff','Compact\nreadout'],fontsize=8);ax.set_ylabel('1200-frame latency (ms)');ax.set_title('One trajectory, GPU');ax.legend(frameon=False)
    fig.savefig(ROOT/'confirmation.png',dpi=170);plt.close(fig)
if __name__=='__main__':
    t=render()
    headings=dict(overview='主要时域',strong='同信息的强对照',selected='按来源选择的部署方案',long='分时域与当期尾段',per='四个受迫雷诺数',
                  cross='两种跨主干协议',budget='生产入口成本',dyn='时间干预与记忆',geo='两种损失分解与平面敏感性',gate='独立重拟合的标量门控',
                  value='共同状态的 100 帧后果',numeric='共同历史的双精度方向探针',reli='初始化能否预报参考风险')
    body='\n\n'.join('## '+headings[k]+'\n\n'+v for k,v in t.items())
    (ROOT/'TABLES.md').write_text('# 冻结确认的完整比较\n\n'+body+'\n');plot()
