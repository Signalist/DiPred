"""Generate the Chinese research report and figure from the registered raw scores."""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from registry import ROOT,read
from scores import QUERIES
from summarize import OUT,LOCKED

def fmt(v):
    return f'{v:.2f}'
def main():
    c=pd.read_csv(OUT/'point_contrasts.csv')
    d=pd.read_csv(OUT/'prob_contrasts.csv.gz')
    prof=pd.read_csv(OUT/'point_domains.csv.gz')
    pdq=pd.read_csv(OUT/'prob_domains.csv.gz')
    lin=pd.read_csv(ROOT/'lineage.csv')
    speed=pd.read_csv(LOCKED/'latency.csv')
    skill=pd.read_csv(OUT/'skill_transfer.csv')
    scope={'validation':'源选择','outer':'整 Re 外层','fresh':'追加数值受控圆柱','old_panel':'已用跨域面板'}
    def stat(role,arm,ref,frame=c,domain='all',cohort='registered',query=None):
        q=frame[(frame.role==role)&(frame.arm==arm)&(frame.ref==ref)&(frame.domain==domain)&(frame.cohort==cohort)]
        if query is not None:q=q[q['query']==query]
        return q.iloc[0]
    text=['# 观测内误差能否改善强预测器的选择与剩余风险？','',
       '在真实 DiPred 项目上运行了由编码代理执行的 AutoResearch 修改、提交、训练、评分和保留循环。主问题是两个已发布端点在短前缀上的实际失误，能否识别未来 20 帧的局部风险。训练与评估全程使用原速度单位。','',
       '## 点预测','',
       '下表比较在源验证锁定的七场仿射预测与新增有符号误差头。MSE 乘 10⁶。改善率以各行相应参照为分母；区间按整条轨迹配对重抽。屏蔽组获得相同观测、容量、训练和端点，使用活动与漂移替代新增的误差量。原有冻结端点本身可以读取历史误差特征。','',
       '|面板|轨迹|仿射 MSE|有符号 MSE|屏蔽 MSE|对仿射改善 % [95% 区间]|对屏蔽改善 %|','|---|---:|---:|---:|---:|---:|---:|']
    for role,label in scope.items():
        a=stat(role,'affine_signed','affine');b=stat(role,'affine_signed','affine_mask')
        text+=[f'|{label}|{a.n}|{a.reference*1e6:.2f}|{a.absolute*1e6:.2f}|{b.reference*1e6:.2f}|{a.gain:.2f} [{a.lo:.2f}, {a.hi:.2f}]|{b.gain:.2f}|']
    text+=['','所有整窗、时间平均场、去均动态、u/v、20 个提前量和各条件的绝对值存于 [点预测表](tables/point_conditions.csv.gz)。[成对比较含整工况区间](tables/point_contrasts.csv)。','',
       '## 误差状态与工况','',
       '两个截点都先用截点前观测独立发布两个端点的未来场，再对完全落在 X 内的六帧计算相对损失与有符号偏差。左端重复首帧改变了截点任务；超过六步的效果来自源域训练。早期观测上的相对误差方向对未来整窗的命中率，以及同文件去中心后两个优势的相关性如下。它们是可识别性诊断，未用作选型标签。','',
       '|面板/域|文件|相对优劣命中率|同文件相关|有符号对历史重训改善 %|新增头对仿射 %|','|---|---:|---:|---:|---:|---:|']
    for r in skill.itertuples():
        a=stat(r.role,'signed','history_only',domain=r.domain);b=stat(r.role,'affine_signed','affine',domain=r.domain)
        text+=[f'|{scope[r.role]} / {r.domain}|{r.files}|{r.agreement:.1%}|{r.within_file_r:.2f}|{a.gain:.2f}|{b.gain:.2f}|']
    text+=['','该主干贡献对比重新拟合相同自由度的预测头，并把需要 DiPred 的岭端点替换为第二个历史端点。同权重替换另存 [依赖性诊断](runs/locked/dependency.csv.gz)。结果同时包含端点质量与后续组合的贡献，不能识别单独的某层去噪机制。','',
       '## 概率预测','',
       '概率集合使用 32 个独立整场成员，同时回答六项查询。点预测的 flow 对照单独使用 16 对反向样本。下表为六项原单位 CRPS 的均值 ×1000。峰值查询通常有更大的绝对量级，所以下表须结合逐查询结果阅读。','',
       '|面板|仿射＋可分离|误差中心＋可分离|再换前缀尺度|只换整场协方差|直接任务联合|原生 K32|','|---|---:|---:|---:|---:|---:|---:|']
    pf=pd.read_csv(OUT/'prob_files.csv.gz')
    for role,label in scope.items():
        vals=pf[pf.role==role].groupby('arm').crps.mean()*1000
        text+=['|'+label+'| '+' | '.join(fmt(vals[k]) for k in ('affine_sep','center_sep','prefix_sep','center_fullcorr','direct_task','native_iid32'))+' |']
    text+=['','固定有符号均值和残差尺度后的分解，正值表示候选 CRPS 更低。直接任务模型对六个物理查询的标准化剩余量拟合联合高斯，包含拟合集可辨识的查询偏差，并把同一抽样向量提升到一个完整场。它对登记查询有意义，其他空间位置的分布未经验证。','',
       '|追加圆柱查询|中心对仿射 %|前缀尺度对活动尺度 %|整场对可分离相关 %|可分离对直接联合 %|90% 覆盖 / 宽度|','|---|---:|---:|---:|---:|---:|']
    for q in QUERIES:
        a=[stat('fresh',k,l,d,query=q).gain for k,l in [('center_sep','affine_sep'),('prefix_sep','center_sep'),('center_fullcorr','center_sep'),('center_sep','direct_task')]]
        b=pf[(pf.role=='fresh')&(pf.arm=='center_sep')&(pf['query']==q)].mean(numeric_only=True)
        text+=['|'+q+'|'+'|'.join(fmt(v) for v in a)+f'|{b.coverage:.1%} / {b.width:.5f}|']
    text+=['','分开报告下/上侧 pinball、下/上漏报、中心偏差及宽度，详见 [逐条件概率表](tables/prob_conditions.csv.gz) 与 [逐查询配对区间](tables/prob_contrasts.csv.gz)。整场非可分离协方差来自源域标准化误差矩阵的高斯投影，其边际方差与可分离对照匹配。前缀尺度替代实验使用同一个相关因子。直接任务联合同时改变查询的位置与形状，不能用它对其他方法的优势单独归因于协方差。','',
       '## 时间成本与数据谱系','',
       '相对同一条完整 X，仿射基线发出一次原生预测（4 次去噪）。有符号头另发两次左填充短前缀预测，共 12 次去噪。独立历史重训的发布入口不构建主干，去噪次数为零。下列是同一 A100、单例 12 次热启动端到端发布的实测中位数。','',
       '|发布路径|中位数 ms|P90 ms|','|---|---:|---:|']
    for a in speed.itertuples():text+=[f'|{a.arm}|{a.median_ms:.2f}|{a.p90_ms:.2f}|']
    text+=['','冻结头在拟合库上一次性解双精度正规方程，随机训练种子不适用。每臂覆盖同一批窗口。验证访问次数、真实运行时长和权重身份见 [结果账本](results.tsv) 与 [逐次证据](evidence.jsonl)。','',
       '|面板|原登记文件|内容唯一文件|对仿射收益，原登记 / 内容唯一 %|','|---|---:|---:|---:|']
    for role,label in scope.items():
        v=lin[lin.role==role]
        a=stat(role,'affine_signed','affine');b=stat(role,'affine_signed','affine',cohort='unique') if v.unique.any() else None
        text+=[f'|{label}|{len(v)}|{v.unique.sum()}|{a.gain:.2f} / '+(fmt(b.gain) if b is not None else 'NA')+'|']
    text+=['','追加文件属于邻近项目 TransPDE 训练池，主干预训练文件成员身份未能完整恢复。新文件选择排除了此前登记的保留名单。排重核查覆盖登记窗口的逐帧内容、连续五帧、起点、先前内容索引及追加原始 u/v 流。相同 Re 的数值与实测独立报告。整 Re 外层只对本轮拟合和选型隔离。所有旧面板仅属开发证据。','',
       '## 研究定位','',
       '保留源锁定的强仿射作为部署点模型。新头是依赖主干和历史端点的条件组合器；纯历史重训有独立发布路径。概率模块是独立的条件风险读出。区域均值、空间差和极值的得失必须逐项判断。','',
       '下一阶段只保留两项实验。第一，在另一个设施的同一几何内取得不同动态状态的独立轨迹，用相同物理预测时距检验短前缀效用。第二，在这些独立轨迹上锁定相同查询均值和尺度，对比直接任务联合、可分离与整场协方差，单独检验峰值偏差。']
    (ROOT/'REPORT.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':main()
