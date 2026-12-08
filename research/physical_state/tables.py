"""Render the complete-panel point, pulse and distribution tables from trajectory-level statistics."""
import pandas as pd
from .data import HERE,OUT,ROLES


def markdown(columns,rows):
    lines=['| '+' | '.join(columns)+' |','|'+'|'.join(['---']*len(columns))+'|']
    return '\n'.join(lines+['| '+' | '.join(str(x) for x in row)+' |' for row in rows])


def main():
    summary=pd.read_csv(OUT/'summary.csv').set_index(['role','protocol','method'])
    ci=pd.read_csv(OUT/'contrasts.csv')
    cols=[(r,p) for r in ROLES for p in ('A','B')]
    names=['源 A','源 B','12 A','12 B','22 A','22 B','圆柱 A','圆柱 B']
    def score(r,p,method,metric='mse'):
        return 1e6*summary.loc[(r,p,method),metric]
    def f(v):
        return f'{v:.2f}'
    lines=['# 完整面板与匹配对照','各表先在文件内平均，再对文件等权平均。MSE 单位为速度² ×10⁻⁶，CRPS 单独列示。']
    for stage,title,arms in [
        ('short','同一起报状态的 20→20 探针',['reference','residual','conditioned','physical','direct','scrambled']),
        ('long','各自运行 20→180 的局部演化头',['reference','residual','conditioned','physical','direct','scrambled']),
        ('delay','冻结非线性时延算子，20→180',['physical','residual','direct','scrambled']),
        ('common','去掉学习的物理算子后重训，20→180',['shared','amplitude']),
        ('base','历史原权重重放，20→180',['native','simple_s109','corr'])]:
        rows=[[a]+[f(score(r,p,stage+'/'+a)) for r,p in cols] for a in arms]
        if stage=='base':
            rows.append(['TS-42 K4 点均值']+[f(score(r,p,'ts/TS')) for r,p in cols])
            rows.append(['CL 三种子等权']+[f(sum(score(r,p,'cl/CL-'+str(s)) for s in [42,7,109])/3) for r,p in cols])
        lines.extend(['## '+title,markdown(['方法']+names,rows)])
    rows=[]
    for role,p in cols:
        s=ci[(ci.role==role)&(ci.protocol==p)&(ci.target=='long/physical')&(ci.metric=='mse')]
        ref=s.iloc[0].strongest
        d=s[s.reference==ref].iloc[0]
        delay=ci[(ci.role==role)&(ci.protocol==p)&(ci.target=='delay/physical')&(ci.reference==ref)&(ci.metric=='mse')].iloc[0]
        rows.append([role,p,ref,f(score(role,p,'long/physical')/(1-d.gain/100)),
                     f'{d.gain:.2f} [{d.lo:.2f}, {d.hi:.2f}]',f'{delay.gain:.2f} [{delay.lo:.2f}, {delay.hi:.2f}]'])
    lines.extend(['## 相对目标面板上事后最低的已有方法',
                  '候选旧分母含 TS 归档各模型/种子、复放的 CL 各种子及本轮实际重放的 TS、CORR、SimpleRes 与原生主干。使用目标数据挑出的旧赢家只作覆盖核查。正式分母仍为源锁定的 A affine_mask 和 B stack。',
                  markdown(['面板','协议','旧赢家','旧 MSE','局部物理头 % [95% 区间]','时延物理头 % [95% 区间]'],rows)])
    rows=[]
    for role,p in cols:
        for method in ('long/physical','delay/physical'):
            s=ci[(ci.role==role)&(ci.protocol==p)&(ci.target==method)&(ci.reference=='long/reference')].set_index('metric')
            rows.append([role,p,method,*[f(s.loc[k,'gain']) for k in ['mse','mean','dynamic','high_k','high_t','tail']]])
    lines.extend(['## 相对协议参照的分量改善率','正数表示误差下降。high_k 与 high_t 分别为高空间与高时间频带的复系数误差功率。',
                  markdown(['面板','协议','候选','完整 %','均值 %','动态 %','high_k %','high_t %','末60 %'],rows)])
    rows=[]
    prob=pd.read_csv(OUT/'table-probability.csv')
    for role,p in cols:
        s=prob[(prob.role==role)&(prob.protocol==p)].set_index('arm')
        rows.append([role,p,*[f(1000*s.loc[k,'crps']) for k in ['TS','reference','physical']],
                     f(100*s.loc['physical','range_coverage']),f(1000*s.loc['physical','range_width'])])
    lines.extend(['## 四成员概率评分','数值为逐格点经验 CRPS ×1000。TS 使用原成员，其他中心沿用同一生成机制的去中心扰动。在 A 各方法自身的历史不同。极差覆盖按最小至最大成员区间计算。',
                  markdown(['面板','协议','TS','参照中心','物理中心','物理范围覆盖 %','宽度 ×1000'],rows)])
    pulse=pd.read_csv(OUT/'table-pulse.csv')
    rows=[]
    for role in ROLES:
        for endpoint in ('issued180','issued_tail','native_tail'):
            s=pulse[(pulse.role==role)&(pulse.endpoint==endpoint)&(pulse.target=='physical')].set_index('reference')
            rows.append([role,endpoint,f(s.loc['reference','gain']),f(s.loc['reference','lo']),f(s.loc['reference','hi']),
                         f(s.loc['direct','gain']),f(s.loc['conditioned','gain'])])
    lines.extend(['## A 仅在第五窗施加修正','共同实际后续预测器。前三个数对比零干预，后两列对比在相同根状态施加相应头的干预。issued_tail 和 native_tail 包含第六至九窗。',
                  markdown(['面板','评分','相对零 %','下界 %','上界 %','相对直接 %','相对条件残差 %'],rows)])
    (HERE/'TABLES.md').write_text('\n\n'.join(lines)+'\n')

if __name__=='__main__':
    main()
