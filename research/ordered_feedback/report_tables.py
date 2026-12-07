"""Render the published numbers directly from the whole-file tables."""
import pandas as pd
from .register import RESULT,HERE,read
from .head import ARMS

def line_table(headers,rows):
    return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join('---' for _ in headers)+'|']+['|'+'|'.join(map(str,r))+'|' for r in rows])
def main():
    scores=pd.read_csv(RESULT/'scores.csv').set_index(['role','protocol','arm'])
    paired=pd.read_csv(RESULT/'paired.csv').set_index(['role','protocol','arm','versus','metric'])
    files=pd.read_csv(RESULT/'file-seed.csv.gz')
    roles=['selection','locked12','historical22','cylinder7']
    refs=read(RESULT/'reference.json')
    audit=read(RESULT/'audit.json')
    sec=[]
    def write(title,text):sec.append('## '+title+'\n\n'+text)
    def stats(v):return f'{v.gain_pct:+.2f}% [{v.ci_low:+.2f}, {v.ci_high:+.2f}]'
    rows=[]
    for proto,ref in refs.items():
        for role in roles:
            a=scores.loc[role,proto,'ordered']
            b=scores.loc[role,proto[0],ref]
            c=paired.loc[role,proto,'ordered','reference','mse']
            rows.append([proto,role,int(c.files),f'{b.mse*1e6:.2f}',f'{a.mse*1e6:.2f}',stats(c),
                         f'{b["tail"]*1e6:.2f} / {a["tail"]*1e6:.2f}',f'{b.dynamic*1e6:.2f} / {a.dynamic*1e6:.2f}',
                         f'{int(c.wins)}/{int(c.files)}'])
    write('有序状态头与源验证参照',line_table(['协议','面板','轨迹','参照 MSE','有序 MSE','相对改善 [95%]','末 60 参照 / 有序','去均动态 参照 / 有序','获益文件'],rows))
    oldrows=[]
    for proto in ('A','B'):
        anchor=['native','simple','mean318','archived_direct','free_fresh','strong_free_s42','split','corr','affine','affine_mask']
        if proto=='B':anchor+=['simple_s109','P0','P1','P2','stack']
        for arm in anchor:
            oldrows.append([proto,arm,*[f'{scores.loc[(role,proto,arm),"mse"]*1e6:.2f}' for role in roles]])
    write('按相同协议重新发行的主要旧权重',line_table(['协议','模型',*roles],oldrows)+'\n\n各旧种子及刷新后重启时钟的结果在 scores.csv 中。')
    rows=[]
    for proto in ('B','Bstatic'):
        for arm in ARMS['B']:
            values=[scores.loc[(role,proto,arm),'mse']*1e6 for role in roles]
            rows.append([proto,arm,*[f'{v:.2f}' for v in values]])
    write('相同预算的已揭示残差重训消融',line_table(['参照设置','输入 / 状态',*roles],rows))
    comparison=[]
    for proto in ('A','B'):
        for role in roles:
            hist=files[(files.role==role)&(files.protocol==proto)&(files.kind=='historical')]
            vals=hist.groupby(['arm','file']).mse.mean().groupby('arm').mean()
            best=vals.idxmin()
            comparison.append([proto,role,best,f'{vals[best]*1e6:.2f}',f'{100*(1-scores.loc[(role,proto,"ordered"),"mse"]/vals[best]):+.2f}%'])
    write('旧模型在各面板的事后最低值',line_table(['协议','面板','事后最低的已发布权重','MSE','有序头相对该值'],comparison)+'\n\n此处使用结果作历史参照的覆盖核查。正式分母始终由五个源验证文件预先选定。')
    rows=[]
    for proto in ('A','B','Bstatic'):
        for versus in ARMS[proto[0]][1:]:
            rows.append([proto,versus,*[stats(paired.loc[role,proto,'ordered',versus,'mse']) for role in roles]])
    write('有序头相对每种匹配对照的轨迹配对改善',line_table(['协议','分母',*roles],rows))
    rows=[]
    for proto in ('B','Bstatic'):
        for versus in ('reference','direct','mean','shuffle','raw_pair','mask','phase','spatial'):
            rows.append([proto,versus,*[stats(paired.loc[role,proto,'ordered',versus,'warm']) for role in roles]])
    write('第 2 至 9 窗的描述性复核',line_table(['设置','有序头的分母',*roles],rows)+'\n\n第一窗尚无成熟误差。此表使用开始有真实误差后的 160 帧，主检验仍为预先锁定的全部 180 帧。')
    rows=[]
    for role in roles:
        for method in ('native','simple','affine_mask'):
            q=paired.loc[role,'B_vs_A',method,'same weights, only refresh changes','mse']
            rows.append([role,method,stats(q)])
    write('只改变真值刷新',line_table(['面板','相同冻结预测器','B 相对 A 的改善'],rows))
    rows=[]
    for proto in refs:
        for role in roles:
            d=files[(files.role==role)&(files.protocol==proto)&(files.arm=='ordered')]
            z=d.groupby('file').mean(numeric_only=True).mean()*1e6
            alpha=max(0,z.A/(2*z.Q)) if z.Q else 0
            rows.append([role,proto,f'{z.A:.3f}',f'{z.Q:.3f}',f'{z.A-z.Q:+.3f}',f'{z.A_mean-z.Q_mean:+.3f}',
                f'{z.A_dyn-z.Q_dyn:+.3f}',f'{alpha:.3f}',f'{alpha*z.A-alpha*alpha*z.Q:.3f}'])
    write('同一输入状态下的方向与幅值',line_table(['面板','协议','A 对齐','Q 能量','本块净增益','其中均值','其中去均','离线最优非负幅值','离线上限增益'],rows)+
          '\n\nA=2〈真实剩余误差, 新修正〉，Q=〈新修正, 新修正〉，取相同候选路径的本块参照。离线上限只在所有场共享一个幅值且方向固定时成立。该系数读取评估目标，未用于发行。')
    forks=pd.read_csv(RESULT/'fork-summary.csv')
    rows=[]
    for role in roles:
        for proto in refs:
            d=forks[(forks.role==role)&(forks.protocol==proto)].set_index(['alpha','component'])
            rows.append([role,proto,*[f'{d.loc[(a,k),"gain"]*1e6:+.3f}' for a in (.5,1.) for k in ('pulse','propagation')]])
    write('共同根状态的一次干预',line_table(['面板','协议','半幅当块','半幅后续合计','全幅当块','全幅后续合计'],rows)+
          '\n\n每个根的后续窗口先求和，再等权平均根、起点和文件。A 使用历史实验的固定 SimpleRes 续推，B 使用同一冻结学习头、相同未来刷新流，只改变此次发行和其成熟误差。根为第 2、5、8 块，种子 42。')
    rows=[]
    for proto,ref in refs.items():
        for role in roles:
            b=scores.loc[(role,proto[0],ref),'first20']
            a=scores.loc[(role,proto,'ordered'),'first20']
            rows.append([proto,role,f'{b*1e6:.2f}',f'{a*1e6:.2f}',f'{100*(1-a/b):+.2f}%'])
    write('第一窗 20→20 回归',line_table(['协议','面板','参照','有序头','改善'],rows))
    costs=pd.read_csv(RESULT/'fit-costs.csv')
    evals=pd.read_csv(RESULT/'replay-costs.csv')
    cfg=read(RESULT/'pulse-training/decision.json')
    write('运行核对',f"54 个正式检查点，{audit['frame_files']} 组逐帧文件，共 {audit['predicted_blocks']:,} 次按轨迹计的整块预测。常规拟合墙钟合计 {costs.seconds.sum()/60:.1f} 分钟，记录的评分墙钟合计 {evals.seconds.sum()/60:.1f} 分钟；两者都含部分共享机器争用。B 缓存重用的准备时间另存 *-tape.json。失稳标记为 {audit['any_unstable']}。源传播梯度探针的两个模型另行归档。通过尾部梯度的源 MSE 为 {cfg['results']['through_tail']['mse']*1e6:.2f}，截断为 {cfg['results']['truncated']['mse']*1e6:.2f}，源最强参照为 {cfg['reference']*1e6:.2f}。两种冻结尾部前向的最大差为 {cfg['tail_forward_diff']:.2g}，输入梯度范数为 {cfg['tail_input_gradient']:.4g}。".replace('54 个正式检查点',str(audit['matched_weights'])+' 个正式检查点'))
    (HERE/'TABLES.md').write_text('# 物理 MSE 和配对归因\n\n单位为物理速度平方 ×10⁶，改善率大于零表示误差降低。selection、locked12、historical22 和 cylinder7 分别为 5、12、22、7 个完整文件。Bstatic 只用于归因。\n\n'+'\n\n'.join(sec)+'\n')
if __name__=='__main__':main()
