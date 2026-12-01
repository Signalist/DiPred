"""Verify complete, case-paired external evaluations and render their tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from .facility import ARMS, PERIODS, SEEDS, CASES, REGISTRATION, OUT


def render():
    raw = pd.read_csv(OUT / 'facility_windows.csv.gz', dtype={'case':str})
    table = pd.read_csv(OUT / 'facility_case_scores.csv', dtype={'case':str})
    comp = pd.read_csv(OUT / 'facility_comparisons.csv', dtype={'period':str})
    ids = json.loads((OUT / 'facility_identity.json').read_text())
    assert ids['registration'] == REGISTRATION
    assert {r['case'] for r in ids['cases']} == set(CASES)
    keys = ['case','domain','seed','arm']
    expected = len(CASES)*2*len(SEEDS)*len(ARMS)
    assert len(raw) == expected*49 and len(table) == expected*len(PERIODS)
    assert len(table[keys].drop_duplicates()) == expected
    assert not raw.duplicated(keys+['first']).any() and not table.duplicated(keys+['period']).any()
    assert set(raw.seed) == set(SEEDS) and set(raw.arm) == set(ARMS)
    assert np.isfinite(raw.mse).all() and (raw.mse >= 0).all()
    assert np.isfinite(table.mse).all() and (table.mse >= 0).all()
    if all(row['finite_target']==1.0 for row in ids['cases']):
        for lo, hi in PERIODS:
            v=raw[(raw['first']>=lo) & (raw['first']<=hi)].groupby(keys).mse.mean()
            u=table[table.period.eq(f'{lo}-{hi}')].set_index(keys).mse
            np.testing.assert_allclose(v,u.loc[v.index],rtol=1e-7,atol=1e-12)
    rows = ['# 独立水槽的冻结迁移结果', '',
            '五条轨迹来自同一独立实验设施，分别对应发布者指定的五个振动分支。只使用每条最初 20 帧，按原始时间索引连续预测 980 帧。以下各表等权平均工况，表内正数为平滑交接相对该对照的 MSE 降幅。三个种子在工况内平均。[预注册](FACILITY_PROTOCOL.md) · [逐窗误差](results/facility_windows.csv.gz) · [逐工况完整表](results/facility_case_scores.csv)', '']
    main = ['native','reference','opod_compact_ordered','initialmean','last_frame','wide_open']
    labels = ['原生 FNO','独立参考','重训开环读出','前缀均值','末帧保持','同一交接开环']
    for domain, name in [('forced','受迫来源，主要比较'),('station','静止来源，次要比较')]:
        rows.extend(['## '+name,'','| 时域 | MSE | '+' | '.join(labels)+' |',
                     '|---|---:|'+'---:|'*len(main)])
        for lo,hi in PERIODS:
            period=f'{lo}-{hi}'
            d=comp[(comp.domain==domain)&(comp.period==period)].set_index('against')
            rows.append('| '+f'{lo}–{hi} | {d.mse.iloc[0]:.7g} | '+' | '.join(f'{d.loc[m,"improvement"]:+.2f}%' for m in main)+' |')
        rows.append('')
    rows.extend(['## 受迫来源的逐分支比较','','| 分支 | 时域 | 交接 MSE | 对 FNO | 对参考 | 对重训开环 | 对前缀均值 |','|---|---|---:|---:|---:|---:|---:|'])
    for case in CASES:
        for period in ('1-200','161-200'):
            d=table[(table.case==case)&(table.domain=='forced')&(table.period==period)]
            mse=d.groupby('arm').mse.mean()
            rows.append('| '+f'{case} {d.branch.iloc[0]} | {period} | {mse.widesmooth:.7g} | '+' | '.join(f'{100*(1-mse.widesmooth/mse[m]):+.2f}%' for m in main[:4])+' |')
    main_comp=comp[(comp.domain=='forced')&comp.period.isin(['1-200','161-200'])&comp.against.isin(main[:4])]
    assert len(main_comp)==8
    passed=int((main_comp.improvement>0).sum())
    rows.extend(['',f'预登记的八项主要比较中，交接有 {passed}/8 项降低误差。五个工况即使方向全部一致，精确双侧符号检验的最低 p 值仍为 0.0625。后续使用这些文件须保留本次评估的使用史。[采样、空间裁剪与完整性记录](results/facility_identity.json) · [对照与胜数](results/facility_comparisons.csv)',''])
    (OUT.parent/'FACILITY_RESULTS.md').write_text('\n'.join(rows))


if __name__ == '__main__':
    render()
