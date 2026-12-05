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
    out=['# 冻结主干的独立贡献','',
    '输入为已观测的 20 帧速度。每个窗口只调用一次冻结 DiPred，共四次原生去噪。所有点预测都覆盖后续 20 帧，按原始轨迹等权。下表为排除内容重复后的物理 MSE × 10⁶，数值越低越好。主干独立改善以同架构、同来源、同预算的纯历史重训模型为分母。完整模型固定为种子 42，单独列出的其他种子用于复现。','']
    for role,name in [('confirmation','首次独立确认'),('replication','独立复现')]:
        if not (ROOT/f'{role}_absolute.csv').exists():continue
        out+=['## '+name,'',result(role),'',f'[原始逐帧 MSE](unified_{role}_point.csv.gz) · [文件配对区间]({role}_file_pairs.csv) · [同一轨迹的采样间隔对照]({role}_within_file_cadence.csv) · [动态分解]({role}_absolute.csv) · [概率指标]({role}_probability.csv)','']
    (ROOT/'PROSPECTIVE_RESULTS.md').write_text('\n'.join(out).rstrip()+'\n')
if __name__=='__main__':main()
