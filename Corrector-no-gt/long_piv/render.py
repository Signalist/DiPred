"""Build the study tables and manuscript summary from the published, trajectory-paired scores."""
import json
import pandas as pd
from .io_data import ROOT,RESULTS

DISPLAY={'cylinder':'静止圆柱','controlled_cylinder':'受迫圆柱','foil':'NACA0025 翼型','shang':'独立水槽','naca':'NACA4418 开发'}
BLIND=('cylinder','controlled_cylinder','foil','shang')


def table(head,rows):
    return '| '+' | '.join(head)+' |\n|'+'|'.join(['---']+['---:']*(len(head)-1))+'|\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in rows)


def main():
    paired=pd.read_csv(RESULTS/'comparisons.csv.gz')
    p=paired[(paired.scope=='average')&(paired.metric=='mse')].set_index(['domain','system','span','arm','reference'])
    common=pd.read_csv(RESULTS/'common_attribution.csv').set_index(['domain','system','span'])
    parts=pd.read_csv(RESULTS/'rollout_attribution.csv').set_index(['domain','system','span'])
    crossed=pd.read_csv(RESULTS/'backbone_contrasts.csv')
    stable=pd.read_csv(RESULTS/'precision_summary.csv')
    archived=json.loads((RESULTS/'release_audit.json').read_text())
    checks=json.loads((RESULTS/'reproduction.json').read_text())
    cost=json.loads((RESULTS/'timing.json').read_text())['measurements']
    def get(d,arm='plus',ref='minus',span='mean200',sys='fno_cylinder'):
        return p.loc[(d,sys,span,arm,ref)]
    def fmt(v,interval=False):
        if interval and v.n>1:
            return f'{v.effect:+.3f} [{v.sim_low:+.3f}, {v.sim_high:+.3f}]'
        return f'{v.effect:+.3f}'
    def drop(v):
        return f'{v:+.2f}'
    prim=[]
    for d in BLIND:
        prim.append([DISPLAY[d],int(get(d).n),fmt(get(d,'center','native'),True),
                     fmt(get(d),True),fmt(get(d,span='tail200'),True),fmt(get(d,'plus','energy'),True)])
    strength=[]
    for d in BLIND:
        strength.append([DISPLAY[d],fmt(get(d,'native','persistence')),fmt(get(d,'native','prefix_mean')),
                         fmt(get(d,'center','prefix_mean')),fmt(get(d,'plus','prefix_mean')),
                         fmt(get(d,'center','native','mean800')),fmt(get(d,span='tail800'))])
    att=[]
    for d in BLIND:
        v=parts.loc[(d,'fno_cylinder','mean200')]
        att.append([DISPLAY[d],drop(v.total_pp),drop(v.center_mean_pp),drop(v.center_fluct_pp),drop(v.signed_rollout_pp)])
    ctx=[]
    for d in BLIND:
        ctx.append([DISPLAY[d],fmt(get(d)),fmt(get(d,'common_plus','common_minus')),
                    fmt(get(d,'plus','shuffle')),fmt(get(d,'plus','early')),fmt(get(d,'plus','late')),
                    f"{int(get(d).positive)}/{int(get(d).n)}"])
    inter=[]
    for d in ('naca',)+BLIND:
        c=crossed[(crossed.domain==d)&(crossed.span=='mean200')&(crossed.left=='legacy_fno')].iloc[0]
        ci=f'{c.difference_pp:+.3f} [{c.low95:+.3f}, {c.high95:+.3f}]' if c.n>1 else f'{c.difference_pp:+.3f}'
        inter.append([DISPLAY[d],fmt(get(d,sys='legacy_dipred')),fmt(get(d,sys='legacy_fno')),ci,fmt(get(d,sys='fno_naca')),fmt(get(d))])
    tol=[]
    for d in BLIND:
        for sp,lab in [('mean200','1–200'),('tail200','161–200')]:
            v=get(d,span=sp)
            marg='单记录' if v.n==1 else '、'.join(str(t)+'%' for t in (.25,.5,1.) if v.sim_low>=-t and v.sim_high<=t) or '区间超出三档'
            norm=paired.query("domain==@d and system=='fno_cylinder' and span==@sp and arm=='plus' and reference=='minus' and scope=='average' and metric=='scaled_mse'").iloc[0]
            tol.append([DISPLAY[d],lab,fmt(v),f'{v.mean_per_re:+.3f}',fmt(norm),marg])
    full=pd.read_csv(RESULTS/'common_attribution.csv')
    totals=full[full.span=='mean800']
    failure=int(totals.failed.sum());nwindows=int(totals.windows.sum())
    max_change=(stable.effect-stable.frozen_delta_over_fp64_reference_pct).abs().max()
    one=get('shang');f=get('controlled_cylinder')
    doc=[]
    doc.append('# 换掉预测骨干后，总误差下降能否证明学到了残差的时间方向？')
    doc.append('**可以在有预测能力的 FNO 上分开这两件事。** 在受迫圆柱的 20 条独立确认记录上，背景和幅值校正使 200 帧 MSE 降低 **5.28%**。保留训练学到的方向，相对反号却使 MSE 高 **0.070%**。中心同时比初始化时间均值低 22.86%，九个 Re 都优于这一简单参照。这组实测给出了相同主干、相同目标和相同时域上的直接反例。')
    doc.append('预先指定的主要实验给出了不同结果。静止圆柱上，原始 FNO 的 200 帧 MSE 比初始时间均值低 **70.21%**。加入背景与幅值中心后，误差反而增加 **19.83%**。正向相对反号的点估计为 **+0.327%**，同时区间 **[−0.318%, +0.780%]**。这份独立确认仍允许小幅正向或反向效应。')
    doc.append(f'独立水槽的 Re=413 单条长记录给出更大的分离。圆柱训练 FNO 的中心校正降低前 200 帧 MSE {get("shang","center","native").effect:.2f}%，沿用训练得到的方向却比反号高 {abs(get("shang").effect):.2f}%。8 个起点都来自同一次连续记录。在这个跨设施任务上，无方向中心的 MSE 仍比直接使用初始时间均值高 94.08%。')
    doc.append('![跨骨干、跨测量的方向检验](cross_backbone.png)')
    doc.append('## 设计与独立性')
    doc.append('从 `6283917` 延续原翼型研究。对公开 FNO2d 的四层谱算子分别以 46 条翼型和 46 条静止圆柱轨迹训练，每个来源各三个种子。输入与输出都是双通道 32×64 网格、各 20 帧，每次使用自身发布的预测继续推进。FNO 学习相对上一帧的修正；最后 250 次优化显式反传四个连续预测窗。主干训练后冻结。通用校正器在本来源的训练历史上拟合块均值拉回、波动缩放和有符号增量。对照包括两种直接持续预测、原主干、无方向中心、能量匹配、乱序及只在首窗或首窗后启用方向。另把同一份旧翼型修正器（包括参数、模板和方向拟合）放到 DiPred 和 NACA-FNO 后，比对只换骨干的效果。[FNO 原论文](https://arxiv.org/abs/2010.08895) · [实验登记](PROTOCOL.md)')
    doc.append('RealPDEBench 的公开时间窗索引在训练和测试间重复使用轨迹名。确认数据只采用测试索引中完全缺席于训练索引的整条记录。静止圆柱、受迫圆柱和 NACA0025 各 20 条，分别覆盖 20、9、14 个 Re。每条记录在 0、1440、2880 帧启动，三次都只看头 20 帧。所用 Arrow 版静止与受迫圆柱网格为 64×128，翼型为 128×256，均用面积平均至 32×64。实际逐文件检查时间坐标，三个数据集相邻存储帧均隔 0.005；按该秒制时间轴，200/400/800 帧分别为 1/2/4 秒。项目网页概述另给出 0.0025 秒和更高的实测分辨率。这里采用的是所用文件的版本和步长。[官方数据版本](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/0ae4426085d250787f96d5456bc0d30ce5f277d2) · [官方场景说明](https://realpdebench.github.io/datasets/cylinder/)')
    doc.append('独立水槽为 Re 413、20 Hz 的 8,000 个顺序测量时刻，按物理坐标确定横纵轴，保留原始激光阴影及固体区零值。单条记录取 8 个不重叠的 820 帧片段，预测 800 帧即 40 秒。只给描述性点估计。NACA4418 的 12 条旧开发记录用作源内回归检查。RealPDEBench 在本工作区其他项目中曾被研究，独立性指本研究的训练和参数选择；水槽另有独立的发布设施与文件身份。所有模型、目标文件、起点及主要判据在 `a754fbe` 推送后才开始评分。[水槽测量](https://zenodo.org/records/20765567) · [公开封存](results/freeze.json)')
    doc.append('## 实测结果')
    doc.append('下表均为相对对照的 MSE 百分比降幅，正值表示误差降低。文件内先平均起点及三个种子，每个 Re 内再平均文件，以 Re 为抽样单位、8,000 次配对重采样。下表区间按两个预定时段使用双侧 97.5% 百分位数，提供跨这两个时段的 Bonferroni 同时覆盖。其他数据域和对照的区间只作描述，多种方法之间没有全局显著性声明。')
    doc.append(table(['目标域','独立 Re','中心对原 FNO，1–200','正向对反号，1–200','正向对反号，161–200','正向对等能量，1–200'],prim))
    doc.append('“正向”在这里专指源训练权重施加到传播奇分量上的符号。判断实际流体的传播方向另需物理测量。每个模型都沿自己的预测独立滚动。比较初始均值与最后一帧可以判断原主干的绝对能力。跨域时，即使校正大幅优于原 FNO，仍可能落后于廉价持续预测。800 帧累计效应和最后 40 帧的当期效应分别呈现。')
    doc.append(table(['目标域','原 FNO 对末帧','原 FNO 对初均值','中心对初均值','正向对初均值','中心对原 FNO，1–800','正向对反号，761–800'],strength))
    doc.append('### 哪个分量降低了误差')
    doc.append('将原主干到正向模型的误差差值分为“原主干到无方向中心”的块均值项、块内波动项，以及“无方向中心到正向”的独立闭环差。下表三项都除以同一原主干 MSE，因此可直接相加，单位为百分点。')
    doc.append(table(['200 帧','总降幅','中心的均值项','中心的波动项','方向项及其闭环后果'],att))
    doc.append('同一中心历史上切换正反号可以隔离当窗的作用。各方法独立滚动后，总效应还包含之前改变状态的后果。只在首窗或只在首窗之后启用方向的对照各自生成完整轨迹。')
    doc.append(table(['200 帧','正向对反号','共同历史正向对反号','正向对乱序','全程对仅首窗','全程对仅首窗后','正向优于反号的 Re'],ctx))
    doc.append('### 哪些结论随着骨干或训练域改变')
    doc.append('旧校正栈在两种骨干上共享全部校正参数，源内均取翼型实测数据。两种骨干各有其训练过程，所以此对照隔离了更换已训练预测器的影响，无法仅归因于某一网络层。表内前两列比较同一反号干预，第三列为其跨骨干差及按同一 Re 联合重采样的 95% 区间。最后两列更换通用 FNO 的训练数据，主干和校正器随训练域一同改变。')
    doc.append(table(['200 帧方向降幅','旧栈+DiPred','旧栈+NACA-FNO','只换骨干的差（百分点）','翼型训练通用 FNO','圆柱训练通用 FNO'],inter))
    c=crossed[(crossed.domain=='cylinder')&(crossed.left=='legacy_fno')&(crossed.span=='mean200')].iloc[0]
    doc.append(f"保持旧校正栈固定时，静止圆柱上的 200 帧方向降幅由 DiPred 的 {fmt(get('cylinder',sys='legacy_dipred'))}% 变为 FNO 的 {fmt(get('cylinder',sys='legacy_fno'))}%。工况配对的骨干差为 {c.difference_pp:+.3f} 个百分点（描述性 95% 区间 {c.low95:+.3f} 至 {c.high95:+.3f}）。这个反号效应在实际量级上很小，但它直接说明了同一方向权重的收益也取决于所接的预测器。")
    doc.append('### 小效应、工况异质性与数值精度')
    doc.append('下面用三种权重核对结论：先平均各 Re 的物理 MSE 再算百分比、先在各 Re 内算百分比再平均、以及各起点先除以其初始化能量。最后一列列出完全包含相应区间的预设对称界限。预先声明的主要推断限于静止圆柱，其余域为描述性敏感性分析。平均效应的界限不约束单个工况。[各 Re 配对](results/by_condition.csv.gz) · [判读规则](INTERPRETATION.md)')
    doc.append(table(['数据','时段','物理 MSE 百分比','各 Re 百分比等权','初始能量标准化','可支持的平均效应界限'],tol))
    doc.append(f'原 FP32 共同历史审计有 **{failure:,}/{nwindows:,}** 个策略、种子、起点、窗口组合超过预设的 10⁻⁴ 阈值。发布结果完整保留这些记录。对实际发布场，用 FP64 把正反 MSE 差精确拆为块均值误差、中心化能量及与真实波动的有符号内积。另在两个通用 FNO 的全部原中心轨迹上重做 FP64 对照，先从每帧减去同一参考帧再计算时间均值，避免近静态预测的大数相减。正反块均值和波动能量的初始化尺度归一化差异最大为 {stable.max_normalized_mean.max():.2g}、{stable.max_normalized_energy.max():.2g}；与原始共同历史的方向效应在全部汇总时段最多相差 {max_change:.4f} 个百分点。完全静态中心无法仅靠缩放制造非零波动，该控制显式返回有效性标记。[原数值偏差](results/common_attribution.csv) · [双精度复核](results/precision_summary.csv) · [可复用对照函数](equal_energy.py)')
    scale_rows=[]
    for d in BLIND:
        z=stable[(stable.domain==d)&(stable.source=='cylinder')&(stable.span=='mean200')].iloc[0]
        scale_rows.append([DISPLAY[d],f'{100*z.direction_rms_over_truth:.2f}%',f'{z.direction_cosine:+.4f}',f'{z.effect:+.3f}',f'{z.fixed_scale_effect:+.3f}',f'{int(z.identifiable_windows)}/{int(z.windows)}'])
    doc.append('在共同历史上，将有符号增量的大小与对齐分开。以同一个方向、固定为初始化波动 RMS 四分之一时的正反预测作敏感性对照。下表中的真值波动仅用于评分。固定尺度是事后诊断。')
    doc.append(table(['圆柱训练 FNO，1–200','方向 RMS / 真波动 RMS','方向-真波动余弦','原幅度正反降幅','固定幅度正反降幅','可计算方向的窗口'],scale_rows))
    doc.append('独立水槽中，圆柱训练模型的有符号增量 RMS 仅约为真波动 RMS 的 1.2%，其方向与真波动的平均余弦约为 −0.164。将幅度固定到同一参考值后，该方向仍输给反号。因此在这条记录上，训练缩幅过小不足以单独解释符号失配。')
    doc.append('## 可用于投稿的论点')
    doc.append('总 MSE、空间能谱和时间相关各自描述不同的预报性质。受迫圆柱给出的实证支持一个可复用的审查步骤：在相同输入、块均值和波动能量下改变残差方向，再与各方法的长期自主预测核对。聚合误差降低可以与时间方向无益甚至有害同时发生。静止圆柱的主要结果也约束了这条结论的适用范围，当前数据仍允许小幅方向收益。此前的双未来与剪切流研究解释了可辨识性和表示覆盖的区别，实测提供不同骨干与不同设施上的具体验证。')
    doc.append('已有 PDE-Refiner 从不同空间频率的误差解释长滚动失效，APEBench 用跨架构的多种滚动指标评估神经模拟器。本研究额外比较固定均值和能量的一对有符号预测，明确量化其当窗对齐如何与累计闭环损失分离。正交模态拟合与平方损失分解本身已有先例。适用范围仍是双通道 PIV、两类骨干及受测读出；各跨域差异同时包含几何、时间尺度或背景误差的改变。水槽单一 Re 无法给出设施总体的置信区间。[PDE-Refiner](https://papers.neurips.cc/paper_files/paper/2023/hash/d529b943af3dba734f8a7d49efcb6d09-Abstract-Conference.html) · [APEBench](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d9875ebcf74bccdc5076acab0dbee62c-Abstract-Datasets_and_Benchmarks_Track.html) · [前轮反事实与剪切流对照](../residual_evolution/REPORT.md)')
    doc.append('**Manuscript abstract.** Does lower rollout error establish that a residual corrector has learned the direction of temporal evolution? We intervene on a signed residual while matching the forecast mean and fluctuation energy. We evaluate two backbone families, three training seeds, and continuous 800-frame rollouts on experimental velocity fields. On 20 held-out stationary-cylinder conditions, the uncorrected Fourier neural operator substantially outperforms the initial mean. Its calibrated center nevertheless increases 200-frame error by 19.83%, while the forward-versus-reversed effect is inconclusive. On forced cylinders the same center reduces error by 5.28%, although the source-trained sign performs slightly worse than reversal. In a separate water channel the center reduces error by 14.68%, while the signed correction loses 5.55% to its reversal. The initial time mean remains stronger than either calibrated model on the external water-channel record. These comparisons identify where closed-loop gains can coexist with poor directional alignment. Their interpretation depends on forecast horizon, calibration domain, and the strength of the underlying predictor.')
    doc.append('## 复现与运行成本')
    times={m['arm']:m['median_ms'] for m in cost if m['system']=='fno_cylinder'}
    mx=max(v['max_relative_delta'] for group in checks['independent_raw_replay'].values() for v in group.values())
    doc.append(f"完整发布计 {archived['window_rows']:,} 个窗口行、{archived['frame_rows']:,} 个逐帧行。A100、batch 1 的 200 帧中位耗时，静止圆柱 FNO 为 {times['native']:.1f} ms，中心为 {times['center']:.1f} ms，方向修正为 {times['plus']:.1f} ms。从公开封存另行导出源码，在不同路径由原文件重建两套训练数据，并以种子 42 重训两种来源 FNO，模型张量逐项一致。独立载入两设施的原始网格与另一套重采样/NumPy 评分实现，在 400 个窗口分数上最大相对偏差为 {mx:.2g}。重训使用宿主已有的 CUDA PyTorch。其他重复按同一封存实施，并提供逐帧数据。[完整性与归档回归](results/release_audit.json) · [源码重建与独立评分](results/reproduction.json) · [复现命令](REPRODUCE.md)")
    (ROOT/'REPORT.md').write_text('\n\n'.join(doc)+'\n')


if __name__=='__main__':
    main()
