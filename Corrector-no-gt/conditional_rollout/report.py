"""Generate the manuscript-facing tables from measured condition-paired effects."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import OUT,ROOT,WEIGHTS,dataset
from .seal import PERIODS

def table(names,rows):
    return '\n'.join(['| '+' | '.join(names)+' |','|'+'|'.join(['---']+['---:']*(len(names)-1))+'|']+
                     ['| '+' | '.join(map(str,row))+' |' for row in rows])

def main():
    p=pd.read_csv(OUT/'comparisons.csv.gz')
    c=pd.read_csv(OUT/'components.csv.gz')
    gates=pd.read_csv(OUT/'gates.csv.gz')
    numeric=pd.read_csv(OUT/'precision.csv');diag=pd.read_csv(OUT/'center_diagnosis.csv')
    audit=json.loads((OUT/'audit.json').read_text());cost=json.loads((OUT/'cost.json').read_text())
    rebuild=json.loads((OUT/'reproduction.json').read_text());win=json.loads((OUT/'freeze.json').read_text())['selected']
    labels={'new_cylinder':'静止圆柱','new_foil':'翼型','new_fsi':'流固耦合','new_controlled_cylinder':'受迫圆柱'}
    def item(ref,sp='mean200',dm='new_cylinder',model='fno',arm=win,scope='average'):
        z=p[(p.domain==dm)&(p.model==model)&(p.span==sp)&(p.arm==arm)&(p.reference==ref)&(p.scope==scope)];assert len(z)==1
        return z.iloc[0]
    def fmt(r,ci=False):
        s=f'{r.effect:+.2f}%'
        return s+(f' [{r.sim_low:+.2f}, {r.sim_high:+.2f}]' if ci and r.n>1 else '')
    def fx(k):return f'{k:.2f}'
    def part(ref,sp):
        return c[(c.domain=='new_cylinder')&(c.model=='fno')&(c.span==sp)&(c.arm==win)&(c.reference==ref)].iloc[0]
    span_names={k:f'{20*lo+1}–{20*hi}' for k,(lo,hi) in PERIODS.items()}
    doc=['# 无新增观测时，何时应把尾迹相位参考反馈给强预测器？']
    doc.append(f"在预先留出的 26 个静止圆柱雷诺数工况上，条件化残差修正使强 FNO 的前 200 帧 MSE 降低 **{item('native').effect:.2f}%**，第 161–200 帧降低 **{item('native','tail200').effect:.2f}%**。原 FNO 的前 200 帧 MSE 已比初始均值低 {item('initial_mean',arm='native').effect:.2f}%。相比独立运行同一相位参考，修正器前 200 帧仍降低 {item('adapt_alone').effect:.2f}%，末 40 帧降幅为 {fmt(item('adapt_alone','tail200'),True)}。")
    doc.append('![独立工况上的误差与机制分解](conditional_results.png)')
    doc.append('## 为什么旧中心会损害强主干')
    doc.append('源拟合与开发以完整 Re 隔离，分别 34、12 个。两组都曾用于原 FNO 的训练。旧实现在原生轨迹上拟合 12 个背景/幅值系数一次，之后的两轮只更新方向。本轮保持参数维数、取值域、归一化与前 200 帧训练目标，比较在原生历史上的单窗拟合、自己的历史上重估、相同优化器和预算下切断或保留梯度传播。表中均为相对原 FNO 的 MSE 降幅。')
    drows=[]
    for method,label in [('archive','原发布中心'),('ls1','重新用原生历史拟合'),('ls2','在中心自己的历史重估一次'),('ls3','重估两次'),('ls4','重估三次'),('detached','10 窗累积损失，每窗截梯度'),('unrolled','同预算，反传 10 窗')]:
        s=diag[(diag.type=='training')&(diag.seed=='average')&(diag.arm==method)].set_index(['role','span'])
        drows.append([label,*[fmt(s.loc[idx]) for idx in [('fit','mean200'),('dev','mean200'),('dev','tail200'),('dev','mean800')]]])
    doc.append(table(['同一 12 参数中心','拟合 1–200','开发 1–200','开发 161–200','开发 1–800'],drows))
    doc.append('分布错配解释了部分中期损害；连续重估有振荡。多窗反传改善了拟合风险，开发的 800 帧表现却恶化。后窗对首窗系数的单独梯度和中心差分逐种子核验，冻结主干零权重梯度。另一组完全固定系数，只换参考场和可收缩的空间。开发 200 帧从初始均值拉回的 −7.6% 变为只换源长期背景的 −3.5%，保护前两个尾迹模态后分别约 +0.1%、+0.6%。参考偏差、误伤可预测运动与优化时域均有影响；该实验无法为这些因素计算唯一的因果占比。[训练及判别表](results/center_diagnosis.csv)')
    doc.append('## 实际发布的修正器')
    doc.append('只给真实初始化 20 帧。用初始速度尺度从 34 个源工况选择三个近邻，在各自的二维尾迹平面定位初始相位。旋转方向与一至三阶空间谐波由源测量学习。利用入口、出口、整体流速和前缀相位变化修正 80、200、400 帧的角速度偏差。拟合时按整个 Re 留一，频率模型同样交叉拟合。再将前缀相对于相位参考的误差分为平均场和带符号斜率，各取局部平滑与其余分量。用相位增量的常数、正弦和余弦项及八个提前量节点，估计这四个场的未来贡献。由此得到物理参考轨迹 R。记忆记录相对 R 的物理异常，跨窗口的主干预测会重新计算。')
    doc.append('每窗发布 V = B(X) + g·[R − B(X)]，下一窗输入就是 V。g 的 20 个有效系数分五个提前量阶段拟合，输入含初始化重建误差、近邻频率分歧和当前参考与主干的偏差大小。超出源支持范围时 g 可为零。g 拟合的目标同时包括近端与长端自主滚动，每段梯度最多跨十窗。训练残差在该策略的实际输入上重新计算。更复杂的备选方案分别控制相位、幅值，或额外计算 B 在参考历史上的偏差，全部数据与训练日志保留。[判别过程](DECISIONS.md) · [前置协议](PROTOCOL.md) · [开发集完整排序](results/development_rank.csv)')
    doc.append('## 冻结后的独立结果')
    doc.append('同一轨迹内先平均起点及种子，再在同一 Re 内平均文件。下列降幅以对照 MSE 为分母，正值表示选定方法更好。按完整 Re 配对重采样 8,000 次。前 200 帧与 161–200 帧的双侧 97.5% 边际区间对两个时段作 Bonferroni 校正；其他时域、对照及跨模型比较用于描述。')
    base=[]
    for sp in PERIODS:
        r=item('native',sp);base.append([span_names[sp],f'{r.ref_risk:.6g}',f'{r.risk:.6g}',fmt(r,sp in ('mean200','tail200')),int(r.positive),
                         fmt(item('initial_mean',sp)),fmt(item('archive',sp)),fmt(item('adapt_alone',sp),sp in ('mean200','tail200'))])
    doc.append(table(['时段','原 FNO MSE','选定方法 MSE','对原 FNO','受益 Re / 26','对初始均值','对旧中心','对独立相位参考'],base))
    comparisons=[('sym','单独拟合、无顺序的修正器'),('adaptfixed','固定系数的子空间修正'),('same_level','同权重，前缀异常只保留平均'),('same_clock','同权重，关闭前缀异常预测'),('reverse_prefix','同权重，前缀异常倒序'),('within_shuffle','同权重，打乱每窗动态修正'),('block','同权重，只发布块均值修正'),('locked','同权重，锁定主干块均值'),('reset','每窗以当前预测重新建立相位记忆'),('nofeedback','同权重，主干只反馈自身'),('openfit','独立训练的开环集成'),('transport','分别控制参考偏差和扰动传播')]
    doc.append(table(['对照','1–200','161–200','1–800'],[[lab,*[fmt(item(a,s),s=='mean200') for s in ('mean200','tail200','mean800')]] for a,lab in comparisons]))
    doc.append('主实验中三个种子对原 FNO 的 200 帧降幅为 '+ '、'.join(fmt(item('native',scope=str(k))) for k in (7,42,109))+'。关闭发布反馈与按开环重新训练是不同对照。前 200 帧，单独拟合的开环集成与所选方法的差值为 '+fmt(item('openfit'),True)+'，800 帧累计差值为 '+fmt(item('openfit','mean800'))+'。同样的门控直接换成平均异常时，前 200 帧差值为 '+fmt(item('same_level'),True)+'。因此主要结论限于有序相位参考和反馈的作用；有符号前缀斜率单独带来的长期增益较小。')
    doc.append('### 收益来自哪里')
    rows=[]
    for sp in ['first20','mean200','tail200','mean800','tail800','tail1200']:
        r=part('native',sp);rows.append([span_names[sp],*[fx(r[k]) for k in ('mean_error','fluct_error','plane_radius_loss','plane_angle_loss','outside_mse')],f'{r.ref_plane_cosine:.3f} → {r.plane_cosine:.3f}'])
    doc.append(table(['时段','块均值','块内波动','平面半径','平面角度','平面外','平均平面余弦，原生 → 修正'],rows))
    doc.append('数值是以原 FNO 的 MSE 为分母的百分点。前两项与后面三个空间项是同一损失的两种完整分解。主要周期长于 20 帧，因此块均值误差中包含随涡脱落变化的相位。空间分解投影到初始化选择的首近邻源平面，严格拆成半径误差、角度与幅值耦合的误差和平面外残差。降低角度项也可能因幅值变小，故另列余弦。各窗还发布空间波动能量位置、跨窗跳变和一阶时间增量误差。[逐工况分解](results/conditions_by_seed.csv.gz)')
    for sp in ('mean200','tail200'):
        doc.append(f'在第 {span_names[sp]} 帧的实际发布历史上，将时间变化的修正去均值，去除它与中心波动的投影，双精度比较等均值等能量的正负方向。正向对反号为 {fmt(item("common_fp_minus",sp,arm="common_fp_plus"),True)}，对匹配能量为 {fmt(item("common_fp_energy",sp,arm="common_fp_plus"),True)}。这些是同一输入上的当窗作用，独立闭环的乱序/反馈效应另表报告。')
    doc.append(f'总计 {numeric.windows.sum():,} 个共同历史窗，双精度对照的最大归一化均值、能量、可定义缩放能量差依次为 {numeric.mean_max.max():.2g}、{numeric.energy_max.max():.2g}、{numeric.matched_max.max():.2g}。不可定义的分量窗有 {int(numeric.invalid.sum()):,}/{int(numeric.channels.sum()):,}，全部保留。')
    doc.append('### 何时开启与何时失效')
    transfer=[]
    for d,ms in json.loads((OUT/'freeze.json').read_text())['family'].items():
        for m in ms:
            r=item('native',dm=d,model=m);eff=gates.query('domain==@d and model==@m and span=="mean200"')
            transfer.append([labels[d],m,int(r.n),f'{eff.support.mean():.3f}',fmt(item('initial_mean',dm=d,model=m,arm='native')),fmt(r),fmt(item('initial_mean',dm=d,model=m)),fmt(item('adapt_alone',dm=d,model=m)),fmt(item('unconditional',dm=d,model=m))])
    doc.append(table(['工况','骨干','Re 数','平均支持系数','原生对初均值','修正对原生','修正对初均值','修正对独立参考','门控对无支持限制'],transfer))
    gate=pd.read_csv(OUT/'gate_source_windows.csv.gz');low=gate[gate['first'].between(1,200)].groupby('arm').mse.mean()
    impulses=pd.read_csv(OUT/'gate_source_impulses.csv.gz')
    gg=impulses.groupby('first').g.mean()
    doc.append(f'附加的严格同参数形式对照仅在源拟合/开发进行。一个全局标量、仅由阶段决定的五个标量和状态条件化标量分别训练。开发 200 帧状态版相对前两者降低 {100*(1-low.state/low.fixed):.2f}% 与 {100*(1-low.state/low.lead):.2f}%。在同一开发状态只跳过一次修正，再让两条轨迹恢复原策略，分别评分 20 和 100 帧，记录 {len(impulses)} 次配对干预。首窗平均 g 为 {gg.loc[1]:.2f}，161 帧处为 {gg.loc[161]:.2f}。这些实验能检查决策的反馈后果，尚未建立校准到概率的逐状态受益预测器。[单次决策分叉](results/gate_source_impulses.csv.gz)')
    parts=[]
    for left,right in [(-1,.25),(.25,.75),(.75,2.)]:
        v=impulses[impulses.g.gt(left)&impulses.g.le(right)]
        if len(v):
            parts.append([f'({left}, {right}]',len(v),f'{v.g.mean():.2f}',
                          f'{100*(1-v.on20.mean()/v.off20.mean()):+.2f}%',f'{100*(1-v.on100.mean()/v.off100.mean()):+.2f}%',
                          f'{100*(v.on100<v.off100).mean():.1f}%'])
    doc.append(table(['源开发门控值区间','分叉次数','平均 g','下一窗收益','后五窗累计收益','五窗受益分叉比例'],parts))
    doc.append('同一轨迹上多个分叉相互关联，表中次数用于描述门控行为。')
    doc.append('外部翼型仅少数前缀部分启用，翼型的初始均值仍强于所选预测器。受迫圆柱与流固耦合新队列上的支持门控关闭。受迫圆柱上强制开启反而有益，表明门控也会错过机会。换到另一训练域 FNO 或 DiPred 后分别列出对原主干与对独立参考的结果；相对较弱主干的大幅改善不能直接视作胜过强参照。')
    doc.append('## 工况、可复现性与论文边界')
    doc.append('主要圆柱为不同于旧训练、旧确认的 26 个完整 Re。受迫圆柱的 2 条记录只有 1 个新 Re，翼型 12 条涉及 6 个新 Re，流固耦合 4 条涉及 2 个 Re，各文件均为连续首尾两段。本轮隔离不排除其他项目研究过同一公版。圆柱、受迫圆柱和翼型文件相邻帧时间差为 0.005 s，200、400、800、1200 帧分别为 1、2、4、6 s。FSI 文件的坐标以 1 递增且有 4346 帧。发布者概览给的是 2173 帧版本、间隔 0.002 s；该名义间隔下四个时域为 0.4、0.8、1.6、2.4 s，本次文件到物理秒的换算仍不确定。按工况内配对报告，不跨域合并物理误差。[数据版本](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/0ae4426085d250787f96d5456bc0d30ce5f277d2) · [FSI 原说明](https://realpdebench.github.io/datasets/fsi/) · [记录身份](results/roles.json)')
    times=pd.DataFrame(cost['rows']);tp=times[(times.model=='fno')&(times.horizon==200)].set_index('arm').median_ms
    doc.append(f'完整确认共有 {audit["runs"]} 次模型/种子/数据组合，{audit["frame_rows"]:,} 个逐帧值、{audit["window_rows"]:,} 个逐窗记录。A100 单样本的 200 帧中位时延，原 FNO 为 {tp.native:.1f} ms，独立参考 {tp.adapt_alone:.1f} ms，闭环方法 {tp[win]:.1f} ms。干净提交档案重建源数据与种子 42，数值对账和原始测量上的独立重放列于复现表。封存时的远端提交发布了全部指纹，仓库忽略规则漏掉的权重字节随后按原指纹补齐。[封存说明](PUBLICATION.md) · [独立复现](results/reproduction.json) · [逐帧与记录审计](results/audit.json) · [复现命令](REPRODUCE.md)')
    doc.append('论文可主张的结果是，冻结一个已经优于持续预测的神经算子后，利用初始化定位的相位参考、可观测的历史偏差及选择性反馈，可以在未参与选模的周期尾迹上改善长滚动，并量化哪些时间关系在起作用。单窗再拟合、自主训练与可微展开已有 Solver-in-the-Loop 等先例；相位表示、谐波和背景误差相减也分别有成熟工作。已知数值背景上的误差相减与本实验使用不确定的实测参考不同，但本实验未证明额外分开两项能稳定胜过简单混合。最可信的创新空间是可复核的选择性残差预测及其相位/误差传播证据。开放问题包括跨设施正收益、任意非周期动力学、显著优于同信息的所有强集成，以及残差斜率本身具有大幅长期效果。[Um 等，Solver-in-the-Loop](https://arxiv.org/abs/2007.00016) · [相位自编码器](https://doi.org/10.1063/5.0205718) · [East 与 Pretorius，背景误差相减](https://arxiv.org/abs/1303.1540) · [Berberich 等，良平衡离散](https://arxiv.org/abs/1903.05154)')
    (ROOT/'REPORT.md').write_text('\n\n'.join(doc)+'\n')
    figure(win,part)

def figure(winner,part):
    paths=[np.load(OUT/f'scores_new_cylinder_fno_{s}.npz') for s in (7,42,109)]
    a=paths[0]['arms'].tolist();means=np.mean([d['windows'] for d in paths],axis=0)
    lead=np.arange(10,1200,20);fig,axes=plt.subplots(2,2,figsize=(11,7.1),constrained_layout=True)
    plt.rcParams.update({'font.size':9});cb='#256b78';cr='#a34934';cy='#a87b28'
    ax=axes[0,0]
    for n,l,col,style in [('native','Frozen FNO','#657282','-'),(winner,'Feedback',cb,'-'),('adapt_alone','Reference alone',cr,'--')]:
        ax.plot(lead,1000*means[:,a.index(n),:,0].mean(0),label=l,color=col,ls=style,lw=1.7)
    ax.set(xlabel='Forecast lead (frames)',ylabel='Physical MSE × 1,000',title='A   Continuous stationary-cylinder forecasts')
    ax.legend(frameon=False,fontsize=8)
    ax=axes[0,1]
    re=paths[0]['re'][::2];p=means[:,:,:10,0].mean(2).reshape(26,2,-1).mean(1)
    for n,l,col,mark in [('native','vs frozen FNO',cb,'o'),('adapt_alone','vs reference alone',cr,'x')]:
        v=100*(1-p[:,a.index(winner)]/p[:,a.index(n)])
        ax.scatter(re,v,s=22,marker=mark,color=col,label=l)
    ax.axhline(0,color='.55',linewidth=.7);ax.legend(frameon=False,fontsize=8)
    ax.set(xlabel='Held-out Reynolds number',ylabel='200-frame MSE reduction (%)',title='B   Effect across 26 measured conditions')
    ax=axes[1,0];x=np.arange(4);spans=['mean200','tail200','mean800','mean1200'];w=.23
    for j,(k,lab,col) in enumerate([('plane_angle_loss','Modal angle',cb),('plane_radius_loss','Modal radius',cy),('outside_mse','Outside plane',cr)]):
        ax.bar(x+(j-1)*w,[part('native',s)[k] for s in spans],width=w,label=lab,color=col)
    ax.axhline(0,c='.5',lw=.7);ax.set(xticks=x,xticklabels=['1–200','161–200','1–800','1–1,200'],ylabel='Contribution (percentage points)',title='C   Components of the MSE reduction')
    ax.legend(frameon=False,fontsize=8,ncol=3)
    ax=axes[1,1];g=np.mean([d['gains'][:,:,:,] for d in paths],0)[:,:,0].reshape(26,2,60).mean(1)
    ax.fill_between(lead,np.percentile(g,10,axis=0),np.percentile(g,90,axis=0),alpha=.16,color=cb,label='10th–90th percentile of Re')
    ax.plot(lead,g.mean(0),color=cb,label='Mean')
    ax.axhline(1,color='.6',lw=.8,ls=':');ax.set(xlabel='Forecast lead (frames)',ylabel='Coefficient on the predicted residual',title='D   Deployed correction strength')
    ax.legend(frameon=False,fontsize=8)
    for a0 in axes.flat:
        a0.spines['top'].set_visible(False);a0.spines['right'].set_visible(False);a0.grid(axis='y',alpha=.18)
    fig.savefig(ROOT/'conditional_results.png',dpi=180);plt.close(fig)

if __name__=='__main__':main()
