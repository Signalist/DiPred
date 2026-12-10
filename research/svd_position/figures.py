"""Redraw position research figures exclusively from the published numerical package."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from research.residual_research.figures import COLORS, save, style
from .verify import read_case


LABELS={'P1-tail':'P1 浅层尾能量','P1-sub':'P1 浅层子空间','P1-teacher':'P1 浅层教师谱',
        'P2-tail':'P2 深层尾能量','P2-sub':'P2 深层子空间','P2-teacher':'P2 深层教师谱',
        'P3-spectrum':'P3 修正谱','P3-sub':'P3 修正子空间','P4-spectrum':'P4 最终场谱',
        'P5-energy':'P5 剩余误差能量','P2-time':'P2 时间差分对照','B':'匹配无约束'}


def heatmap(table,col,legend,filename,output,zero=None):
    data=table.pivot(index='arm',columns=col,values='same_step_gain_pct').reindex(list(LABELS)[:10])
    if zero is not None:
        data.insert(0,0.,zero)
    z=data.to_numpy()
    fig,ax=plt.subplots(figsize=(8.4,5.2),layout='constrained')
    color=plt.get_cmap('RdBu_r').copy()
    color.set_bad('#d9d9d9')
    vmax=max(np.nanmax(abs(z)),.01)
    show=ax.imshow(z,cmap=color,vmin=-vmax,vmax=vmax,aspect='auto')
    ax.set(xticks=np.arange(data.shape[1]),xticklabels=[f'{k:g}' for k in data.columns],
           yticks=np.arange(len(data.index)),yticklabels=[LABELS[k] for k in data.index],
           xlabel=legend,title='单种子筛选的选择集物理 MSE 改善（%）')
    ax.grid(False)
    for i,j in np.ndindex(z.shape):
        if np.isfinite(z[i,j]):
            ax.text(j,i,f'{z[i,j]:+.2f}',ha='center',va='center',fontsize=7,
                    color='white' if abs(z[i,j])>.55*vmax else 'black')
    fig.colorbar(show,ax=ax,shrink=.8,label='相对同期无约束模型的改善（%）')
    save(fig,output,filename)


def weights(grid,output):
    valid=grid[grid.arm!='B']
    heatmap(valid[valid['mode']=='fixed'],'lambda_value','固定 λ（12 步）','lambda_heatmap',output)
    heatmap(valid[valid['mode']=='rho'],'rho','校准目标 ρ（40 步）','rho_heatmap',output,zero=0.)
    fig,axes=plt.subplots(2,3,figsize=(11,5.6),layout='constrained')
    for pos,ax in enumerate(axes.flat,1):
        if pos==6:
            ax.set_visible(False)
            continue
        rows=valid[(valid.position==pos)&(valid.status=='ok')]
        for (arm,name),color in zip(rows.groupby('arm'),COLORS):
            for mode,symbol in [('rho','o'),('fixed','x')]:
                current=name[name['mode']==mode].sort_values('lambda_value')
                ax.plot(current.lambda_value,current.same_step_gain_pct,color=color,marker=symbol,
                        linestyle='-' if mode=='rho' else ':',label=LABELS[arm] if mode=='rho' else None)
        ax.set(xscale='log',title=f'位置 P{pos}',xlabel='实际 λ',ylabel='同期 MSE 改善（%）')
        ax.axhline(0,color='.4',linewidth=.7)
        ax.legend(fontsize=7)
    fig.suptitle('实际 λ 与选择集误差（圆点为比率校准，叉号为固定压力对照）')
    save(fig,output,'lambda_curves')


def gradients(registry,statistics,output):
    picked=registry[(registry.phase=='screen')&(registry['mode']=='rho')&(registry.rho==.12)]
    summaries=[]
    for row in picked.itertuples():
        data=pd.read_csv(statistics/row.trace_file).query('id == @row.id')
        nodes=[n for n in data if n.endswith('/cosine')]
        summary=data[nodes].median()
        summaries.append((row.arm,summary))
    table=pd.DataFrame(dict(summaries)).T
    table=table.reindex(list(LABELS)[:10])
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    z=table.to_numpy()
    cmap=plt.get_cmap('coolwarm').copy()
    cmap.set_bad('#c6c6c6')
    image=ax.imshow(z,aspect='auto',cmap=cmap,vmin=-1,vmax=1)
    ax.set(yticks=np.arange(len(table)),yticklabels=[LABELS[k] for k in table.index],
           xticks=np.arange(len(table.columns)),xticklabels=[k.split('/')[0] for k in table.columns],
           title='相同 ρ=0.12 下的逐层梯度余弦中位数')
    ax.tick_params(axis='x',rotation=30)
    ax.grid(False)
    for i,j in np.ndindex(z.shape):
        if np.isfinite(z[i,j]):
            ax.text(j,i,f'{z[i,j]:+.2f}',ha='center',va='center',fontsize=8)
    fig.colorbar(image,ax=ax,shrink=.8,label='梯度余弦')
    save(fig,output,'layer_cosine')


def dynamics(registry,stats,out):
    arms=registry[(registry.phase=='full')&(registry.seed==42)&(registry['mode']=='rho')]
    fig,ax=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
    keys=['B','P1-teacher','P2-teacher','P5-energy']
    for key,color in zip(keys,COLORS):
        selected=arms[arms.arm==key]
        if len(selected)!=1:
            continue
        selected_row = selected.iloc[0]
        z=pd.read_csv(stats/selected_row.trace_file).query('id == @selected_row.id')
        for axis,value,label in zip(ax,('training_mse','validation_physical_mse_pre_update','svd_loss'),
                                     ('标准化训练误差','物理选择误差','原始结构损失')):
            if value in z:
                axis.plot(z.step,z[value].rolling(12,min_periods=1).mean(),color=color,label=LABELS[key])
            axis.set(xlabel='热身后更新步',ylabel=label)
    ax[0].legend(fontsize=7)
    ax[2].set_yscale('log')
    fig.suptitle('同预算完整训练的误差与结构损失（种子 42，12 步滑动均值）')
    save(fig,out,'training_curves')


def lead_curves(data,out):
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.65),layout='constrained')
    full=data[(data.reference=='Native')&(data.lead>0)]
    items=[('SimpleRes','原 SimpleRes'),('SimpleRes-cal','统一幅值 SimpleRes'),('B.rho.0','匹配无约束')]
    for arm in ('P1-teacher','P2-teacher','P5-energy'):
        method=sorted(set(full.method[full.method.str.startswith(arm+'.')]))
        if method:
            items.append((method[0],LABELS[arm]))
    palette=[*COLORS,'#F0A233']
    for (name,label),color in zip(items,palette):
        line=full[full.method==name]
        axes[0].plot(line.lead,line.mse*1e4,color=color,label=label)
        axes[1].plot(line.lead,line.gain_pct,color=color,label=label)
        axes[1].fill_between(line.lead.to_numpy(),line.lower95.to_numpy(),line.upper95.to_numpy(),
                             color=color,alpha=.12)
    native=full[full.method=='SimpleRes']
    axes[0].plot(native.lead,native.reference_mse*1e4,linestyle=':',color='#282828',label='冻结主干')
    axes[0].set(title='历史留出物理误差',xlabel='预测提前量（帧）',ylabel=r'物理 MSE（$\times 10^{-4}$）')
    axes[1].set(title='相对冻结主干改善',xlabel='预测提前量（帧）',ylabel='物理 MSE 改善（%）')
    axes[1].axhline(0,color='#282828',linewidth=.8)
    axes[0].legend(fontsize=7)
    save(fig,out,'lead_curves')


def cases(root,output):
    import json
    packet=json.loads((root/'statistics/field_manifest.json').read_text())
    view=packet['windows'][1]
    candidate=next(m for m in view['models'] if 'best_full_validation_P5' in m['selection'])
    fields,_,_=read_case(root,view['trajectory'],candidate['method'])
    lead=9
    fig,axes=plt.subplots(2,4,figsize=(11,4.5),layout='constrained')
    for ax,key,title in zip(axes.flat,('gt','backbone_pred','residual_gt','pred','corrector','error_after'),
                            ('真实速度','主干预报','真实残差','修正后预报','预测修正','剩余误差')):
        layer=fields[key][0,lead]
        if key in ('corrector','residual_gt','error_after'):
            lim=np.max(abs(fields['residual_gt'][0,lead]))
            lower,upper=-lim,lim
        else:
            lower,upper=np.min(fields['gt'][0,lead]),np.max(fields['gt'][0,lead])
        im=ax.imshow(layer,cmap='RdBu_r',origin='upper',vmin=lower,vmax=upper)
        ax.set(title=title,xlabel='流向网格',ylabel='纵向网格')
        ax.grid(False)
        fig.colorbar(im,ax=ax,shrink=.7)
    for key,label,color in zip(('residual_gt','corrector','error_after'),('真实残差','预测修正','剩余误差'),COLORS):
        y=fields[key+'__sigma'][lead]
        axes[1,2].semilogy(np.arange(1,len(y)+1),np.maximum(y,1e-16),label=label,color=color)
    axes[1,2].set(xlabel='奇异值编号',ylabel='物理奇异值',title='同帧空间谱')
    axes[1,2].legend(fontsize=6)
    for key,label,color in zip(('latent_shallow','latent_deep'),('浅层','深层'),COLORS):
        axes[1,3].plot(np.arange(1,21),fields[key+'__effective_rank'],label=label,color=color)
    axes[1,3].set(xlabel='预测提前量（帧）',ylabel='有效秩',title='隐空间有效秩')
    axes[1,3].legend(fontsize=7)
    fig.suptitle(f'{view["trajectory"]} 起点 {view["origin"]} · 第 {lead+1} 个 Lead 的流向速度')
    save(fig,output,'real_case')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('font',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=True)
    style(a.font)
    stats=a.report/'statistics'
    registry=pd.read_csv(stats/'registry.csv')
    weights(pd.read_csv(stats/'screen_grid.csv'),a.output)
    gradients(registry,stats,a.output)
    dynamics(registry,stats,a.output)
    lead_curves(pd.read_csv(stats/'paired.csv'),a.output)
    cases(a.report,a.output)


if __name__=='__main__':
    main()
