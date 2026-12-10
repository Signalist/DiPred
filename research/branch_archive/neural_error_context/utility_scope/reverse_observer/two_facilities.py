"""Create a common table from complete prospective outputs without pooling physical scales."""
import json
from pathlib import Path
import pandas as pd
HERE=Path(__file__).resolve().parent
NAMES={
'native':'DiPred','simple':'SimpleRes 初版','simple_refit':'SimpleRes 重训','strong':'原强直接修正',
'plain_strong_900':'普通强神经修正','fforma6':'FFORMA6（纯历史）','empirical':'经验逆误差',
'fixed_history_42':'强历史预测','obs_expanded_signed_42_1200':'预登记有符号方向头',
'obs_expanded_library_42_1200':'仅组合已有方向','obs_expanded_history_42_1200':'同方向头的纯历史重训',
'mix_expanded_ridge':'同输入岭回归','mix_expanded_logit':'同输入凸组合',
'spatial_signed_42_1200':'有符号空间图像','spatial_none_42_1200':'同结构无图像','spatial_absolute_42_1200':'同结构绝对值图像',
'spatial_drift_42_1200':'同结构保持首帧回推','spatial_history_42_1200':'同空间结构纯历史重训',
'phase_time_42_900':'单调时间重采样','phase_direct_42_900':'等参加性时间对照','phase_time_history_42_900':'时间重采样纯历史重训'}
ROLES={'ntnu':'NTNU 实测水槽','meshgraphnets':'MeshGraphNets 数值圆柱'}
def main():
    tables=[];pairs=[]
    lines=['# 两个设施的完整 20 帧比较','',
           '各表保留原生物理单位并乘以 10⁶。同一采集内先对窗口取平均，随后对原始采集等权平均。两个设施不合并计算 MSE。正的改善率表示相对表内指明的对照误差下降。','']
    for role,title in ROLES.items():
        manifest=HERE.parent/'cohorts/ntnu'/f'{role}_cache.json'
        if not manifest.exists():continue
        rec=json.loads(manifest.read_text())['records']
        n=sum(len(r['eligible_origins']) for r in rec)
        lines += [f'## {title}','',f'原登记 {len(rec)} 条，获得 {n} 个可配对的 20→20 窗口。','']
        if not n:
            lines+=['所有窗口未通过事先设定的双分量覆盖检查，指标留空。','']
            continue
        d=pd.read_csv(HERE/f'{role}_absolute.csv')
        t=d.query("scope=='registered'").set_index('arm')
        pt=pd.read_csv(HERE/f'{role}_paired.csv')
        tables.append(d.assign(facility=role))
        pairs.append(pt.assign(facility=role))
        lines+=['| 方法 | 1–20 帧 MSE ×10⁶ | 首帧 | 前五帧 | 末五帧 |','|---|---:|---:|---:|---:|']
        for a,lab in NAMES.items():
            v=t.loc[a]
            lines.append('| '+lab+' | '+' | '.join(f'{v[k]*1e6:.2f}' for k in ('mse','first','first5','last5'))+' |')
        lines+=['','| 空间有符号图像对照 | 整窗改善 | 获胜文件 | 配对 95% 区间 |','|---|---:|---:|---:|']
        u=pt.query("scope=='registered' and candidate=='spatial_signed_42_1200'").set_index('reference')
        for a in ('native','simple','simple_refit','strong','plain_strong_900','mix_expanded_logit','spatial_none_42_1200','spatial_absolute_42_1200','spatial_drift_42_1200','spatial_history_42_1200'):
            v=u.loc[a];lines.append(f"| {NAMES[a]} | {v.gain:+.2f}% | {int(v.file_wins)}/{int(v.files)} | {v.lo:+.2f}% 至 {v.hi:+.2f}% |")
        lines+=['',f'[完整 20 帧 MSE]({role}_mse.png) · [相对原生修正率]({role}_native_gain.png) · [强对照逐帧曲线]({role}_matched_mse.png) · [按原始文件]({role}_file.csv) · [按工况和起点]({role}_conditions.csv) · [逐查询概率评分]({role}_probability_summary.csv)','']
    if tables:
        pd.concat(tables,ignore_index=True).to_csv(HERE/'facility_comparison.csv',index=False)
        pd.concat(pairs,ignore_index=True).to_csv(HERE/'facility_comparison_pairs.csv.gz',index=False)
    (HERE/'FACILITY_TABLES.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
