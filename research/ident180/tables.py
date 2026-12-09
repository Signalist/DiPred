"""Format the complete per-method lookup and cost tables from the archived measurements."""
from .common import *

def render():
    lines=['# 全部候选与对照','',
        '误差列以 10⁻⁴ 物理速度平方为单位。J 是各主域相对该任务固定参考的误差比均值。区间为按文件配对的相对改善百分点。末窗列是各主域末窗绝对均值的比值。最差列是主域最大误差比。外推翼型未进入指标。数值伴随面板只计算其两个圆柱域。','']
    def table(header,body):
        lines.extend(['| '+' | '.join(header)+' |','| '+' | '.join(['---']*len(header))+' |'])
        lines.extend('| '+' | '.join(map(str,r))+' |' for r in body);lines.append('')
    for stage in ('outer','numerical'):
        for task in 'AB':
            d=RESULTS/stage/task;s=pd.read_csv(d/'summary.csv');pairs=pd.read_csv(d/'contrasts.csv')
            c=pairs[(pairs.domain=='primary')&(pairs.control==REF[task])].drop_duplicates('arm').set_index('arm')
            cols=[k for k in ['historical','cylinder','controlled_cylinder','airfoil'] if k in s]
            lines.extend(['## '+('重复实测外层' if stage=='outer' else '预登记数值轨迹')+' · '+task,''])
            body=[]
            for r in s.itertuples():
                gain=c.loc[r.arm]
                body.append([r.arm,*[f'{1e4*getattr(r,k):.3f}' for k in cols],f'{r.J:.4f}',f'{r.worst:.4f}',f'{r.absolute_ratio:.4f}',f'{r.tail_ratio:.4f}',
                    f'{gain.gain:.2f} [{gain.low:.2f}, {gain.high:.2f}]',f'{r.gain_native:.2f}',f'{r.gain_simple:.2f}'])
            table(['方法',*cols,'J','最差','绝对比','末窗','相对正式参考改善 % [95%]','对 Native %','对 simple72 %'],body)
    lines.extend(['## B 历史风险','', '分母为在每个真实 H20 上重新运行的 Native。大于一表示历史域 MSE 增加。',''])
    d=RESULTS/'outer/B';frame=pd.read_csv(d/'contrasts.csv')
    frame=frame[(frame.control=='native')&(frame.domain=='historical')].drop_duplicates('arm')
    table(['方法','历史/Native','改善 % [95%]','胜出文件'],[[r.arm,f'{r.J:.4f}',f'{r.gain:.2f} [{r.low:.2f}, {r.high:.2f}]',f'{int(r.wins)}/{int(r.files)}'] for r in frame.itertuples()])
    (HERE/'TABLES.md').write_text('\n'.join(lines).rstrip()+'\n')
if __name__=='__main__':render()
