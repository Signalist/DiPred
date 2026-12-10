"""Render research figures from tables and real physical residual modes."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#646464')


def style(font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({
        'font.family': font_manager.FontProperties(fname=font).get_name(),
        'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.titleweight': 'bold', 'axes.unicode_minus': False,
        'axes.grid': True, 'grid.alpha': .18, 'legend.frameon': False,
        'pdf.fonttype': 42, 'figure.dpi': 125,
    })


def save(fig, directory, name):
    for suffix in ('png', 'pdf'):
        fig.savefig(directory / f'{name}.{suffix}', dpi=220, bbox_inches='tight')
    plt.close(fig)


def band(ax, rows, x, y, color, label):
    group = rows.groupby(x)[y]
    mean, quantiles = group.mean(), group.quantile([.25, .5, .75]).unstack()
    ax.fill_between(mean.index, quantiles[.25], quantiles[.75], color=color, alpha=.14, linewidth=0)
    ax.plot(mean.index, mean, color=color, label=label, linewidth=1.4)
    ax.plot(mean.index, quantiles[.5], color=color, linestyle=':', linewidth=1)


def spectral(frame, directory):
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), layout='constrained')
    for col, (name, caption) in enumerate([('u', '流向速度'), ('v', '横向速度'), ('uv', '速度联合')]):
        rows = frame[frame.form == name]
        rankcols = [f'ns{i}' for i in range(1, 33)]
        for lead, color in zip((1, 5, 10, 20), COLORS):
            values = rows.loc[rows.lead == lead, rankcols].to_numpy()
            x = np.arange(1, 33)
            ax = axes[0, col]
            ax.semilogy(x, values.mean(0), color=color, label=str(lead))
            ax.semilogy(x, np.median(values, 0), color=color, linestyle=':', linewidth=1)
            ax.fill_between(x, *np.quantile(values, [.25, .75], axis=0), color=color, alpha=.13)
        axes[0, col].set(title=caption, xlabel='奇异值序号', ylabel='归一化奇异值')
        for k, color in zip((1, 3, 5, 10, 20), COLORS):
            band(axes[1, col], rows, 'lead', f'e{k}', color, f'秩 {k}')
        axes[1, col].set(xlabel='预测提前量（帧）', ylabel='累计能量比例', ylim=(0, 1.03))
    axes[0, 0].legend(title='提前量（帧）', ncol=2)
    axes[1, 0].legend(ncol=2)
    fig.suptitle('逐帧物理残差谱（实线均值，点线中位数，阴影四分位区间）')
    save(fig, directory, 'svd_spectra')


def spectrum_details(frame, directory):
    rows = frame[frame.form == 'uv']
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), layout='constrained')
    indices = np.arange(1, 33)
    rawcols = [f's{i}' for i in indices]
    for lead, color in zip((1, 5, 10, 20), COLORS):
        values = rows.loc[rows.lead == lead, rawcols].to_numpy()
        axes[0].semilogy(indices, values.mean(0), color=color, label=str(lead))
        axes[0].semilogy(indices, np.median(values, 0), color=color, linestyle=':', linewidth=1)
        axes[0].fill_between(indices, *np.quantile(values, [.25, .75], axis=0), color=color, alpha=.15)
    axes[0].set(title='原尺度奇异值', xlabel='奇异值序号', ylabel='奇异值（物理尺度）')
    axes[0].legend(title='提前量（帧）', ncol=2)
    for role, label, color in zip(('u', 'v', 'uv'), ('流向', '横向', '联合'), COLORS):
        band(axes[1], frame[frame.form == role], 'lead', 'effective_rank', color, label)
    axes[1].set(title='有效秩随提前量变化', xlabel='预测提前量（帧）', ylabel='谱熵有效秩')
    axes[1].legend()
    for k, color in zip((90,95,99), COLORS):
        band(axes[2], rows, 'lead', f'rank{k}', color, f'{k}%')
    axes[2].set(title='联合残差的能量阈值秩', xlabel='预测提前量（帧）', ylabel='所需的截断秩')
    axes[2].legend(title='累计能量')
    save(fig, directory, 'svd_rank_details')


def representative_modes(data, case, directory):
    fig, axes = plt.subplots(4, 5, sharex=True, sharey=True, figsize=(11, 5.9), layout='constrained')
    fields = [[data['u_s'][case, lead-1, k] * np.outer(
        data['u_u'][case, lead-1, :, k], data['u_vt'][case, lead-1, k])
        for k in range(5)] for lead in (1, 5, 10, 20)]
    scale = np.max(np.abs(fields))
    for row, lead in enumerate((1, 5, 10, 20)):
        for k, ax in enumerate(axes[row]):
            im = ax.imshow(fields[row][k], vmin=-scale, vmax=scale, cmap='RdBu_r',
                           origin='upper', aspect='equal')
            ax.set_title(f'模态 {k+1}　σ={data["u_s"][case, lead-1, k]:.2g}', fontsize=8)
            ax.grid(False)
            if row == 3:
                ax.set_xlabel('流向网格')
        axes[row, 0].set_ylabel(f'提前量 {lead}')
    fig.colorbar(im, ax=axes, shrink=.77, label='流向速度模态贡献（物理尺度）')
    fig.suptitle('典型流场的前五个带符号空间模态')
    save(fig, directory, 'signed_spatial_modes')

    fig, axes = plt.subplots(4, 5, sharex=True, sharey=True, figsize=(11, 6), layout='constrained')
    fields = [[np.split(data['uv_s'][case, lead-1, k] * np.outer(
        data['uv_u'][case, lead-1, :, k], data['uv_vt'][case, lead-1, k]), 2, axis=-1)
        for k in range(5)] for lead in (1, 5, 10, 20)]
    scale = np.max(np.abs(np.asarray(fields)))
    for row, lead in enumerate((1, 5, 10, 20)):
        for k, ax in enumerate(axes[row]):
            u, v = fields[row][k]
            im = ax.imshow(v, vmin=-scale, vmax=scale, cmap='RdBu_r', origin='upper', aspect='equal')
            yy, xx = np.mgrid[:u.shape[0]:5, :u.shape[1]:5]
            ax.quiver(xx, yy, u[yy, xx], v[yy, xx], color='#212121', scale=scale*8, width=.004)
            ax.set_title(f'模态 {k+1}　σ={data["uv_s"][case, lead-1, k]:.2g}', fontsize=8)
            ax.grid(False)
            if row == 3:
                ax.set_xlabel('流向网格')
        axes[row, 0].set_ylabel(f'提前量 {lead}')
    fig.colorbar(im, ax=axes, shrink=.77, label='横向速度模态贡献（物理尺度）')
    fig.suptitle('联合分解的带符号速度模式')
    save(fig, directory, 'joint_velocity_modes')


def temporal(edges, data, case, directory):
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 6.2), layout='constrained')
    for ax, lead in zip(axes[0], (1, 9, 19)):
        im = ax.imshow(data['uv_overlap'][case, lead-1, :10, :10], cmap='viridis', vmin=0, vmax=1)
        ax.set(title=f'提前量 {lead} → {lead+1}', xlabel='后一帧模态序号', ylabel='前一帧模态序号',
               xticks=[0, 4, 9], yticks=[0, 4, 9], xticklabels=[1,5,10], yticklabels=[1,5,10])
        ax.grid(False)
    fig.colorbar(im, ax=axes[0], shrink=.8, label='奇异向量绝对内积')
    joint = edges[edges.form == 'uv']
    for k, color in zip((1, 3, 5, 10), COLORS):
        label = f'秩 {k}'
        band(axes[1, 0], joint, 'lead', f'd{k}', color, label)
        band(axes[1, 1], joint, 'lead', f'lag10_d{k}', color, label)
        axes[1, 2].hist(joint[f'maxangle{k}'], bins=np.linspace(0, 90, 24), histtype='step',
                        color=color, density=True, label=label)
    axes[1, 0].set(title='相邻帧', ylabel='投影距离', xlabel='首帧预测提前量（帧）', ylim=(0, 1))
    axes[1, 1].set(title='相隔十帧', ylabel='投影距离', xlabel='首帧预测提前量（帧）', ylim=(0, 1))
    axes[1, 2].set(title='最大主角度分布', xlabel='主角度（度）', ylabel='概率密度')
    axes[1, 0].legend(ncol=2)
    fig.suptitle('联合残差的方向匹配及主子空间连续性')
    save(fig, directory, 'subspace_continuity')


def spatial(rows, data, directory):
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout='constrained')
    example = np.mean(data['residual']**2, axis=(0, 1, 2))
    ax = axes[0, 0]
    im = ax.imshow(example, cmap='magma', origin='upper')
    ax.set(title='跨样本平均残差能量', xlabel='流向网格', ylabel='纵向网格')
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=.72, label='物理平方误差')
    for y, label, color in zip(('grid_edge', 'vorticity_top10', 'shear_top10', 'top10_energy_area'),
                               ('网格边缘', '高涡量区', '高剪切区', '残差最强的区域'), COLORS):
        band(axes[0, 1], rows, 'lead', y, color, label)
    axes[0, 1].set(title='区域能量占比', xlabel='预测提前量（帧）', ylabel='比例')
    axes[0, 1].legend(fontsize=7)
    for y, label, color in zip(('low_frequency', 'mid_frequency', 'high_frequency'),
                               ('低频', '中频', '高频'), COLORS):
        band(axes[1, 0], rows, 'lead', y, color, label)
    axes[1, 0].set(title='空间频带能量', xlabel='预测提前量（帧）', ylabel='比例')
    axes[1, 0].legend()
    band(axes[1, 1], rows, 'lead', 'mse', COLORS[0], '残差能量')
    axes[1, 1].set(title='误差随预测提前量的变化', xlabel='预测提前量（帧）', ylabel='物理均方误差')
    save(fig, directory, 'residual_localization')


def transfer(ax_frame, ax_edges, directory):
    labels = [('assessment', '实测翼型'), ('controlled_cylinder', '实测圆柱'), ('periodic_ns', '周期纳维–斯托克斯')]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.25), layout='constrained')
    for (role, label), color in zip(labels, COLORS):
        frame = ax_frame[(ax_frame['role'] == role) & (ax_frame['form'] == 'uv')]
        edge = ax_edges[(ax_edges['role'] == role) & (ax_edges['form'] == 'uv')]
        band(axes[0], frame, 'lead', 'e5', color, label)
        band(axes[1], edge, 'lead', 'd5', color, label)
        band(axes[2], edge, 'lead', 'lag10_d5', color, label)
    axes[0].set(title='联合能量集中程度', ylabel='前五方向能量比例', xlabel='预测提前量（帧）', ylim=(0, 1))
    axes[1].set(title='相邻子空间', ylabel='秩五投影距离', xlabel='首帧预测提前量（帧）', ylim=(0, 1))
    axes[2].set(title='相距十帧的子空间', ylabel='秩五投影距离', xlabel='首帧预测提前量（帧）', ylim=(0, 1))
    axes[0].legend(fontsize=8)
    fig.suptitle('几何、采样与主干变化下的物理残差结构')
    save(fig, directory, 'transfer_structure')


def predictive_groups(table, directory):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.15), layout='constrained')
    for ax, (feature, title) in zip(axes, [('e5', '按能量集中程度分组'), ('d5', '按子空间连续性分组')]):
        for flag, label, color in [(True, '较强结构', COLORS[0]), (False, '较弱结构', COLORS[1])]:
            rows = table[(table.feature == feature) & (table.high_structure == flag) & (table.lead > 0)]
            ax.fill_between(rows.lead.to_numpy(), rows.lower95.to_numpy(), rows.upper95.to_numpy(),
                            color=color, alpha=.2, linewidth=0)
            ax.plot(rows.lead, rows.gain_pct, color=color, label=label)
        ax.axhline(0., color='.2', linewidth=.7)
        ax.set(title=title, xlabel='预测提前量（帧）', ylabel='SimpleRes 相对改善（%）')
    axes[0].legend()
    fig.suptitle('真残差结构与修正收益（阴影为轨迹重采样区间）')
    save(fig, directory, 'structure_predictability')


def full_test(table, directory):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), layout='constrained')
    for ax, prefix, name in zip(axes, 'CDE', ('奇异值约束', '子空间约束', '联合约束')):
        for ratio, color in zip((.03, .12, .48), COLORS):
            rows = table[(table.method == f'{prefix}-{ratio:.2f}') & (table.lead_start == table.lead_end)]
            ax.fill_between(rows.lead_start.to_numpy(), rows.lower95.to_numpy(), rows.upper95.to_numpy(),
                            color=color, alpha=.15, linewidth=0)
            ax.plot(rows.lead_start, rows.gain_pct, label=f'{ratio:g}', color=color)
        ax.axhline(0., color='.2', linewidth=.7)
        ax.set(title=name, xlabel='预测提前量（帧）', ylabel='相对匹配 SimpleRes 的改善（%）')
    axes[0].legend(title='标定梯度比')
    fig.suptitle('结构损失的 Lead 效应与权重敏感性')
    save(fig, directory, 'ablation_lead')

    aggregate = table[(table.lead_start == 1) & (table.lead_end == 20)]
    fig, ax = plt.subplots(figsize=(8, 3.8), layout='constrained')
    for prefix, name, color in zip('CDE', ('奇异值约束', '子空间约束', '联合约束'), COLORS):
        rows = aggregate[aggregate.method.str.startswith(prefix + '-')].copy()
        x = rows.method.str.split('-').str[-1].astype(float).to_numpy()
        err = np.vstack((rows.gain_pct - rows.lower95, rows.upper95 - rows.gain_pct)).clip(0, None)
        ax.errorbar(x, rows.gain_pct, yerr=err, capsize=4, marker='o', color=color, label=name)
    ax.set_xscale('log')
    ax.set_xticks([.03, .12, .48], labels=['0.03','0.12','0.48'])
    ax.axhline(0., color='.2', linewidth=.8)
    ax.set(title='全量历史测试的结构约束强度扫描', xlabel='标定梯度比',
           ylabel='相对匹配 SimpleRes 的改善（%）')
    ax.legend()
    save(fig, directory, 'ablation_weights')


def baseline(tracks, shrinkage, directory):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.3), layout='constrained')
    tracks = tracks.groupby(['method', 'file', 'lead'], as_index=False)['value'].mean()
    tracks['mse'] = tracks['value'] * 1e4
    for method, title, color in zip(('C0','CS','CM','Native'),
                                    ('已发布 SimpleRes','子空间旧权重','模态旧权重','冻结主干'), COLORS):
        band(axes[0], tracks[tracks.method == method], 'lead', 'mse', color, title)
    axes[0].set(title='全量测试的物理误差', xlabel='预测提前量（帧）', ylabel=r'均方误差（$\times 10^{-4}$）')
    axes[0].legend()
    for method, title, color in zip(('GlobalScale', 'LeadScale'), ('统一幅值', '分提前量幅值'), COLORS):
        rows = shrinkage[(shrinkage.method == method) & (shrinkage.reference == 'SimpleRes') &
                         (shrinkage.lead_start == shrinkage.lead_end)]
        axes[1].fill_between(rows.lead_start.to_numpy(), rows.lower95.to_numpy(), rows.upper95.to_numpy(),
                             color=color, alpha=.2, linewidth=0)
        axes[1].plot(rows.lead_start, rows.gain_pct, color=color, label=title)
    axes[1].axhline(0., color='.2', linewidth=.8)
    axes[1].set(title='幅值校准收益', xlabel='预测提前量（帧）', ylabel='相对已发布 SimpleRes 的改善（%）')
    axes[1].legend()
    save(fig, directory, 'historical_test_baseline')


def training_dynamics(archive, directory):
    import json
    import tarfile

    rows = []
    with tarfile.open(archive, 'r:gz') as bundle:
        for entry in bundle.getmembers():
            seed, _, label = entry.name.partition('-')
            if not seed.isdigit() or not label.endswith('.json'):
                continue
            with bundle.extractfile(entry) as stream:
                trace = json.load(stream)['trace']
            rows.extend(dict(method=label[:-5], seed=int(seed), **point) for point in trace)
    data = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.1), layout='constrained')
    for ax, labels, key, title, ylabel in [
        (axes[0], ('C','E'), 'singular', '奇异值拟合', '奇异值损失'),
        (axes[1], ('D','E'), 'subspace', '子空间约束', '子空间损失'),
        (axes[2], ('D','E'), 'subspace_edges', '子空间覆盖', '有效相邻边比例')
    ]:
        for label, color in zip(labels, COLORS):
            band(ax, data[data.method == label+'-0.48'], 'step', key, color, f'{label} 组')
        ax.set(title=title, xlabel='热身后参数更新步', ylabel=ylabel)
        ax.legend()
    fig.suptitle('强约束臂的训练响应（实线均值，阴影为种子间四分位区间）')
    save(fig, directory, 'training_constraints')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('statistics', type=Path)
    parser.add_argument('modes', type=Path)
    parser.add_argument('font', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    style(args.font)
    args.output.mkdir(parents=True, exist_ok=True)
    spectra, edges, local = [pd.read_csv(args.statistics / (name+'.csv.gz')).query("role == 'assessment'")
                             for name in ('spectra', 'continuity', 'localization')]
    data = np.load(args.modes)
    mse = (data['residual']**2).mean(axis=(1, 2, 3, 4))
    case = int(np.argsort(mse, kind='stable')[len(mse)//2])
    subset = local.iloc[case*20]
    (args.output / 'representative_case.txt').write_text(f'{subset.file}, 起点 {subset.start}\n')
    spectral(spectra, args.output)
    spectrum_details(spectra, args.output)
    representative_modes(data, case, args.output)
    temporal(edges, data, case, args.output)
    spatial(local, data, args.output)
    parts = [pd.concat([frame, pd.read_csv(args.statistics / f'transfer_{key}.csv.gz')])
             for key, frame in [('spectra', spectra), ('continuity', edges)]]
    transfer(*parts, args.output)
    predictive_groups(pd.read_csv(args.statistics / 'predictability_groups.csv'), args.output)
    archive = args.statistics / 'ablation_models.tar.gz'
    if archive.exists():
        training_dynamics(archive, args.output)
    test_path = args.statistics / 'test_paired.csv'
    if test_path.exists():
        tests = pd.read_csv(test_path)
        full_test(tests, args.output)
        baseline(pd.read_csv(args.statistics / 'test_by_trajectory_and_lead.csv.gz'),
                 pd.read_csv(args.statistics / 'shrinkage_paired.csv'), args.output)


if __name__ == '__main__':
    main()
