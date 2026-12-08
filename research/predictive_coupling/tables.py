"""Render complete panel-level comparisons from the checked paired-file score table."""
import numpy as np
import pandas as pd
from .fit import HERE,OUT

def fmt(x):
    if np.isinf(x):return '∞'
    if np.isnan(x):return '—'
    x=x*1e6
    return f'{x:,.2f}' if x<1e5 else f'{x:.3g}'

def render():
    df=pd.read_csv(OUT/'paired-files.csv.gz')
    st=pd.read_csv(OUT/'stability.csv').set_index(['role','protocol','method'])
    rows=['# 180 帧整轨迹结果','',
        '表中数值为原网格物理速度 MSE ×10⁶。每条轨迹同权，神经头在轨迹内平均三个种子。尾段为第 121–180 帧。∞ 表示至少一次发布失败，后续提前量仍进入分母。每个新方法的完成数按起点 × 种子计算。历史基线使用仓库原有的整轨迹评分。','',
        '[逐文件配对分数](results/paired-files.csv.gz) · [含区间及胜出文件数的对照](results/contrasts.csv) · [所有完成数和数值失效](results/stability.csv)','']
    methods=['base/native','base/simple_s109','ts/TS','base/corr','cl/CL-7','delay/physical','reference',
        'coupled','direct','mean','context','past_pca','shuffle','spectral','spectral_direct','state','direct_state','past_pc','shuffle_state']
    for role,title in [('selection','源验证 5'),('locked12','主翼型 12'),('historical22','历史翼型 22'),('cylinder7','控制圆柱 7')]:
        rows.extend(['## '+title,'','| 方法 | A 完整 | A 动态 | A 尾段 | A 完成 | B 完整 | B 动态 | B 尾段 | B 完成 |',
                     '|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for name in methods:
            vals=[]
            for proto in 'AB':
                d=df[(df.role==role)&(df.protocol==proto)&(df.method==name)]
                vals.extend([fmt(d[k].to_numpy().mean()) if len(d) else '—' for k in ('mse','dynamic','tail')])
                key=(role,proto,name)
                if key in st.index:
                    s=st.loc[key]
                    vals.append(f'{s.full_180}/{s.origin_seed_runs}')
                else:vals.append('—')
            rows.append('| '+name+' | '+' | '.join(vals)+' |')
        rows.append('')
    (HERE/'TABLES.md').write_text('\n'.join(rows).rstrip()+'\n')

if __name__=='__main__':
    render()
