"""Render source-sealed Route A evidence from measured CSVs and immutable checkpoints."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
def fmt(a,digits=2):return '/'.join(f'{v:+.{digits}f}' for v in a)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'---|'*len(header)]+['| '+' | '.join(map(str,row))+' |' for row in rows])
def main():
    pairs=pd.read_csv(HERE/'paired.csv',dtype={'step':str})
    full=pairs[(pairs.step=='2250')&(pairs.reference=='strong')]
    fixed=[]
    for arm in ('standard','biv','standard_noscale','cf_var'):
        rows=[]
        for seed in (42,43,44):
            t=full[(full.model==arm)&(full.seed==seed)].iloc[0]
            rows.append((seed,t))
        fixed.append([arm,fmt([v.gain for _,v in rows]),fmt([v.condition_gain for _,v in rows]),
                      fmt([v.worst_condition for _,v in rows]),' / '.join(f'{v.score*1e6:.2f}' for _,v in rows)])
    curve=pd.read_csv(HERE/'physical_42_train.csv').set_index('step')
    physical_values=' / '.join(f'{curve.loc[i,"source_physical"]*1e6:.2f}' for i in (0,2250,2400,4800))
    arms=['physical','standard','sout','sout_std','joint','joint_std','endpoint_std','endpoint_fm_std','weight_window',
          'weight_site','weight_sitewindow','weight_shuffled','weight_condition','weight_file','standard_noscale','biv','biv_noscale',
          'cf_file','cf_var','cf_var_pool','cf_condition','cf_global']
    rows=[]
    for a in arms:
        f=HERE/f'{a}_42_train.csv';g=HERE/'fit_holdout'/f'{a}_42_train.csv'
        if not f.is_file():continue
        x=pd.read_csv(f).query('step==2250').iloc[0]
        y=pd.read_csv(g).query('step==2250').iloc[0] if g.is_file() else None
        rows.append([a,f'{x.source_physical*1e6:.2f}',f'{100*(1-x.source_ratio):+.2f}%',
                     f'{100*(1-y.source_ratio):+.2f}%' if y is not None else '—'])
    timing=pd.read_csv(HERE/'timing.csv').groupby('arm').ms.median()
    cost=pd.read_csv(HERE/'weight_preparation_cost.csv').groupby('arm').seconds.median()
    phys=pd.read_csv(HERE/'diagnostics.csv',dtype={'step':str})
    p0=phys.query('model=="strong"').iloc[0]
    p1=phys.query('model=="standard" and step=="2250"')
    segrows=[]
    for met in ['first','early','late','mean_field','within','lag1','lag4']:
        segrows.append([met,fmt(100*(1-p1[met].values/p0[met]))])
    q=pd.read_csv(HERE/'source_queries.csv.gz')
    qrows=[]
    for tag in ['prior','axis','direct_plus_prior','wide']:
        g=q[q.model==tag]
        qrows.append([tag,*[' / '.join(f'{v:.4f}' for v in g[g['query'].isin(ids)].groupby(['seed','file']).crps.mean().groupby(level=0).mean()) for ids in ([1,2,3],[1,2,3,4,5,6],[6])]])
    receipts=[pd.read_json(p,lines=True) for p in (HERE/'fit_receipts.jsonl',HERE/'fit_holdout'/'fit_receipts.jsonl')]
    updates=sum(d.updates.sum() for d in receipts);seconds=sum(d.seconds.sum() for d in receipts)
    doc=f"""# 直接学习误差均值的源工况证据

在冻结 DiPred 和强直接预测 v 后，用相同的局部空间网络学习 e=y−v。一个按冻结条件尺度加权训练、单次前向输出物理均值的网络，在三个种子上均改善三个源留出工况的总体点预测，算力低于抽样求均值。直接优化未加权物理 MSE 的同容量网络出现过拟合。将对角方差权重作为新算法的主张经不起现有 BIV 方法的对照。

## 比较设计

全量训练使用 7 个 Reynolds 数、31 个原始文件及 899 个起点。源验证的三个完整 Re 10142、16534、21647 均不在训练 Re 中，共 15 个文件、60 窗。主选择量为各 Re 等权的物理 MSE 相对 v 的比值。配对区间在每个 Re 内重抽原始文件；三个 Re 不够估计任意新工况的总体不确定性。这些源文件有历史使用记录。另将原 fit 的 Re 11420 和 24204 整组留出，用其余 5 个 Re 重训列入复核的头。v 和冻结尺度网络在历史训练中见过原 fit，因此第二组只测试新训练头的整工况迁移。全程无外部数据选择。[实验登记](PROTOCOL.md) · [源冻结与哈希](freeze.json)

实际部署读取 X、一次主干生成的 b、强直接 v。输入 z 保留两通道历史均值、40 通道历史相对变化、40 通道 v 相对历史均值及 40 通道 v−b。主网络参数 233,248，joint 增加独立的 2,920 参数输出头。生成比较沿用同一容量的原始宽流和经过验证的四次积分，计算配对 K32 及两组独立 iid K128 均值交叉积的总体风险。无蒸馏。源第一种子依历史登记确定 step2250，其余两种子共用该步。所有法则直接监督真实残差。[实现](mean_model.py) · [抽样与物理评价](evaluate_mean.py)

## 三种子、统一预测分母

下表每格依次为训练种子 42 / 43 / 44。正值代表物理 MSE 降低。最差 Re 为各自源验证的三个条件中的最小改善。

{table(['节点 2250','相对 v 的物理收益 %','等 Re 收益 %','最差 Re 收益 %','物理 MSE ×10⁶'],fixed)}

standard 相对空间差分的物理 MSE 收益为 +2.38/+2.83/+1.97%，相对原宽流配对 K32 为 +0.78/+2.28/+0.51%，相对从两组独立 K128 估计的宽流总体均值为 +0.68/+2.29/+0.52%。相对配对宽流的文件区间在种子 42 和 44 上跨零，种子 44 在一个 Re 上略逊。标准化训练能够用一次网络前向逼近宽流的均值，尚不能主张在各工况和种子上稳定超过它。[配对区间](paired.csv) · [独立 K128 风险](wide_population.csv) · [逐轨迹](physical_files.csv) · [20 帧曲线](point_mse.png) · [相对 Native 的 20 帧修正率](native_rate.png)

{table(['物理分量','standard 相对 v 的三种子 MSE 收益 %'],segrows)}

## 哪个环节有作用

相同真实标签、合法输入、训练样本抽取、学习率日程及配对容量。下表保护固定 2250 更新，只将 fit 内附加留出的模型另列。在七 Re 上试验过的 step4800 等预算和逐种子选择另存。原始物理 MSE 头在第一种子上选择了零输出；其实际训练节点 0 / 2250 / 2400 / 4800 的源物理 MSE ×10⁶ 为 {physical_values}，固定末节点与源最优点分别保留。另有三个种子的匹配确定性精度损失对照，并与实际训练的联合、端点模型区别报告。[训练曲线](source_budget.png) · [各步回执](training_summary.csv)

{table(['训练量或结构干预，种子 42','源物理 MSE ×10⁶','三个源 Re 等权收益','五 Re 拟合、两个 Re 复核'],rows)}

- standard 对物理预测误差使用 1/s² 的逐位置精度加权。physical 对相同物理输出均匀加权。sout 和 sout_std 将输出也乘 s，分别在物理和标准化损失下检验参数化。有界的学习率和步数不能证明所有直接回归都充分收敛。未加权训练在拟合最多能量的坐标时过拟合。在相同 2400 步，最高预测尺度五分位占训练和源 MSE 的 90.94% 和 87.96%；未加权训练对该区训练改善 29.95%、源恶化 3.41%，其余源坐标几乎打平。加权回归对源五个尺度组内的改善依次是 9.75%、16.06%、11.86%、8.33%、1.93%。[按尺度分解](risk_band_summary.csv)
- standard_noscale 同时移除推理中的 log(s) 与尺度汇总，输出保持物理单位。weight_window 只保留每个样本一个标量精度，weight_site 使用 fit 中固定的通道、lead、位置精度，weight_sitewindow 使用两者乘积。weight_shuffled 仅在同一文件中用不重叠起点的精度图作训练权重。weight_condition 和 weight_file 分别按训练 Re 和原始文件取平均；这些加权图只影响训练目标。文件内错配保留较多收益，因此不能将增益全部归于每个起点的即时精度预测。
- joint 与 joint_std 让物理均值头和形状流共享修正网络。形状监督预测真实 e 减去当前模型中心的残差桥速度，中心在该目标中停止梯度。后者使用与加权直接回归相同的中心损失。两者需分别评价中心与生成分布均值。2250 步种子 42 的 joint_std 显式中心相对 v 改善 3.95%，而加入形状流的配对 32 成员均值后改善 1.92%；4800 步时分别为 +2.58% 和 −0.68%。独立源桥在 t=0 经解析 skip 消去源噪声后，其总体均值目标是 E[e/s|z]；以真实监督显式锚定该端点，可比较单次端点读出与 endpoint_fm_std 的附加随机路径训练。未经锚定的旧流 t=0 零输入外推已保留在配对表中。单次端点锚定、可采样联合模型都需与 BIV/单次均值的同预算回归进行比较。
- cf_file 在每个训练源窗口排除自身及全部相距不足 40 的同文件起点，用 26–27 个不交叠的已标注训练窗口估计每个坐标的二阶矩。cf_var 改用中心化、有限样本修正的方差，并同样使用 BIV 的平滑和批归一化。此法训练及推理均无需已训练的尺度网络，推理不需要文件标识、其他时刻或其他文件。cf_condition 从同一 Re 的其他文件取供体，cf_global 从其他全部文件取供体。cf_var_pool 对供体方差作三维局部平均。标签干预证明单独更改该训练窗的实际目标对自身权重的影响为零；同轨迹供体仍可能统计相关。[供体实现](cross_moments.py) · [实际干预核验](crossfit_target_test.json)
- BIV 的权重、批次归一化和方差平滑来自 Mai 等的公式 (4)，本实验把归一化单位平方的 ε 固定为 0.01。此处的方差是冻结模型预测残差尺度的平方或训练供体估计，未宣称物理真值标签受到已知方差的测量噪声。固定正权重若是输入函数，在无限容量、总体 MSE 的设定下并不改变条件均值；有限样本训练、更偏重低尺度区域和正则化都是替代解释。直接权重的来源与计算策略需要与现有工作分开评价。[BIV](https://arxiv.org/abs/2107.04497) · [heteroscedastic NLL 的已有对照](https://arxiv.org/abs/2203.09168)

## 概率用途与成本

额外的 D/T 诊断把学习中心加到同一可分离高斯律，固定 K32 独立成员回答全部查询。每个查询都来自同一组完整场样本，三组新抽样噪声。部署 P 的确定性均值不使用这些成员。

{table(['模型','Q1–3 归一 CRPS','六查询均值','Q6 极值'],qrows)}

该表不能证明均值回归已经恢复联合概率结构。保留了分查询 95% pinball、覆盖、宽度，以及物理和按 s 标准化的边际 pinball。[逐查询](source_queries.csv.gz) · [边际](source_marginals.csv.gz)

同一共享 A100 会话，真实单窗从物理 X 开始交错测时 32 次。中位为强直接 {timing['v']:.2f} ms、加权直接 {timing['direct_precision']:.2f} ms、移除测试尺度 {timing['direct_precision_no_scale']:.2f} ms、宽流配对 8 成员 {timing['wide_paired8']:.2f} ms、32 成员 {timing['wide_paired32']:.2f} ms。每个算法均采用一条冻结主干轨迹与四次原生去噪。共 {int(updates):,} 次正式优化更新（含嵌套留出与失败对照），每步 8 窗。共享设备上各进程墙钟求和 {seconds:.0f} 秒，实验有并发，该和不等同于独占 GPU 秒或实际总历时。另有 4×100 步真实双窗 E0，起点输出等于零，首次更新后主干接收梯度。[同步时延](timing.csv) · [E0](checks.json)

## 复现与研究决定

在此目录运行 `source ../../residual_campaign/setup.sh`。启动 `python issue_mean.py observations.npy forecast.npy --arm standard --seed 42` 即从物理 X 输出涡流速度预测。无尺度候选可将 arm 改为 standard_noscale 或 cf_var。各模型均固定 2250 步。基线及失败运行的命令见 [RUNS.sh](RUNS.sh)；[完整训练记录](fit_receipts.jsonl) 和 [嵌套留出](fit_holdout/paired.csv) 给出可核查范围。E3 的文件锁定、外部评价和决定在项目级报告中另行登记，本路线没有读取 E3 真值。

独立计时会话中，从已驻留 GPU 的全部 899 个训练窗口构造一次权重，冻结尺度网络前向耗时 {cost["released_scale_forward"]:.3f} 秒、交叉拟合二阶矩 {cost["cf_file_moment"]:.3f} 秒、中心化方差 {cost["cf_var_moment"]:.3f} 秒。该计时不包含历史尺度网络的原始训练或公共数据装载。交叉拟合减少依赖，不以此次建权耗时宣称一定更快。[建权成本](weight_preparation_cost.csv) · [真实默认 CLI 回放](default_cli_check.json)

**决定**  将精度加权的一次前向均值与不需独立尺度网络的交叉拟合方差作为强参照。可检验的能力是用较少推理计算获得宽流量级的源点预测及局部训练权重的差异。朴素逆方差和 BIV 已为已有方法，且源结果不能证明在新几何上稳定改善动态。继续用新的、预冻结的条件作迁移检验。
"""
    (HERE/'RESULTS.md').write_text(doc.replace('；','。'))
if __name__=='__main__':main()
