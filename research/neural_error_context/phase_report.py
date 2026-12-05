"""Concise audit table for the two independent registrations, generated directly from raw scores."""
import json
from pathlib import Path
import pandas as pd
from report_fields import ROOT
labels={'numerical_controlled_cylinder':'数值受控圆柱','numerical_cylinder':'数值普通圆柱','numerical_foil':'数值翼型','numerical_fsi':'数值流固耦合','real_controlled_cylinder':'实测受控圆柱','real_foil':'实测翼型','real_fsi':'实测流固耦合'}
def result(role):
    l=pd.DataFrame(json.loads((ROOT/f'{role}_lineage.json').read_text())['files'])
    df=pd.read_csv(ROOT/f'{role}_absolute.csv');d=df[df.scope=='unique']
    piv=d.pivot(index='domain',columns='arm',values='mse')*1e6
    head='| 工况 | 原始文件数 | SimpleRes | 强直接 q | 经验逆误差 | 等预算神经组合 | 重训纯历史 | 完整模型 | 主干独立改善 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|'
    lines=[head]
    for dom,r in piv.iterrows():
        n=l[l.unique & (l.domain==dom)].file.nunique();p=r['neural/mixed/signed/42'];h=r['neural/mixed/xonly/42']
        cols=[labels[dom],n,*[f'{r[k]:.2f}' for k in ('simple_refit','BIV','empirical','exact12_42','neural/mixed/xonly/42')],f'{p:.2f}',f'{100*(1-p/h):+.2f}%']
        lines.append('| '+' | '.join(map(str,cols))+' |')
    return '\n'.join(lines)
def main():
    out=['# 冻结主干的独立贡献','','**数据使用史更正。** 两批输出都在本轮候选权重冻结后计分。跨仓旧评分记录表明，第一批 59 个文件中有 12 个已用于 Corrector 评分，另有 1 个用于拟合；第二批 50 个中有 8 个已用于 Corrector 评分。剩余文件也有其他评估或官方训练池使用史，严格按整个项目首次接触计，目前可认证的文件数为零。下列原始分数保留为冻结重放结果。实际训练池成员身份不能证明该文件曾产生过梯度。[逐文件使用史](utility_scope/cohorts/v5_history_files.csv) · [重新筛选后的结果](utility_scope/cohorts/v5_history_sensitivity.csv)','',
    '输入为已观测的 20 帧速度。每个窗口只调用一次冻结 DiPred，共四次原生去噪。所有点预测都覆盖后续 20 帧，按原始轨迹等权。下表为排除内容重复后的物理 MSE × 10⁶，数值越低越好。主干独立改善以同架构、同来源、同预算的纯历史重训模型为分母。完整模型固定为种子 42，单独列出的其他种子用于复现。','']
    for role,name in [('confirmation','首次冻结重放'),('replication','第二批冻结重放')]:
        if not (ROOT/f'{role}_absolute.csv').exists():continue
        out+=['## '+name,'',result(role),'',f'[原始逐帧 MSE](unified_{role}_point.csv.gz) · [文件配对区间]({role}_file_pairs.csv) · [同一轨迹的采样间隔对照]({role}_within_file_cadence.csv) · [动态分解]({role}_absolute.csv) · [概率指标]({role}_probability.csv)','']
    (ROOT/'PROSPECTIVE_RESULTS.md').write_text('\n'.join(out).rstrip()+'\n')
if __name__=='__main__':main()
