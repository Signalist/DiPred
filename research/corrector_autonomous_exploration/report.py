"""Decision report with explicit comparison populations and evidence levels."""
from collections import defaultdict
import numpy as np
from .common import OUT, ROOT, read_csv, read_json, save_csv
from .registry import gain
from research.corrector_cross_window_spacetime.scoring import paired

DEV='development_extended'
HELD='historical_unique'


def table(header,rows):
    return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join('---' for _ in header)+'|',
                      *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def make():
    R=lambda name:read_csv(OUT/(name+'.csv'))
    scores,contrasts,leads,tracks=map(R,('scores','contrasts','leads','trajectories'))
    f=read_json(OUT/'FROZEN.json')
    scr=R('screening_results')
    aux=read_json(OUT/'auxiliary.json')['rows']
    auxcal=read_json(OUT/'aux_calibration.json')
    cost=R('inference_cost')
    coarse=read_json(OUT/'modes_screening.json')['rows'][0]
    patch=read_json(OUT/'patch_screening.json')
    spec=read_json(OUT/'spectral_screening.json')['rows']
    fit=R('fit_budget')
    budget=read_json(OUT/'experiment_budget.json')
    winner=f['winner']
    formal=f['formal']
    def score(scope,arm):
        return next(r for r in scores if r['split']==scope and r['arm']==arm)
    def ct(scope,arm,control):
        return next(r for r in contrasts if (r['split'],r['arm'],r['control'])==(scope,arm,control))
    def p(v):
        return f'{float(v):+.3f}%'
    def describe(r):
        return f"{p(r['pct'])} [{p(r['lower_pct'])}, {p(r['upper_pct'])}]，{r['improved']}/{r['tracks']} 轨迹改善"
    def perlead(scope,arm):
        return np.array([float(r['mse']) for r in sorted([r for r in leads if r['split']==scope and r['arm']==arm],key=lambda r:int(r['lead']))])
    def early(scope,arm,control):
        a,b=(perlead(scope,n) for n in (arm,control))
        return gain(a[:2].mean(),b[:2].mean())
    def history(scope,arm,tag):
        return next(r for r in R('history_interventions') if (r['split'],r['arm'],r['intervention'],r['lead'])==(scope,arm,tag,'0'))
    def auxgain(row):
        return gain(row['mse'],aux[0]['mse'])
    def matched(arm,step):
        return next(r for r in scr if r['arm']==arm and r['step']==str(step))
    def gains(sc,arm):
        return '，'.join(c+' '+p(ct(sc,arm,c)['pct']) for c in ('A-simple','Simple-2000','Native','S3','IB_EN'))
    def md(text):
        paragraphs.append(text)
    paragraphs=[]
    md('# 单阶段跨窗口误差传导与时空结构研究')
    md(f"**正式开发选择为 {winner}。** 492 开发窗相对同宽简单残差头 A-simple 的物理 MSE 下降 {describe(ct(DEV,winner,'A-simple'))}；历史去重 264 窗为 {describe(ct(HELD,winner,'A-simple'))}。相对最早 3042 参数 Simple-2000，历史去重降幅为 {describe(ct(HELD,winner,'Simple-2000'))}。两个简单残差基线的整窗降幅均未达到 50%。")
    md('## 特殊保留标记')
    retained=[
        ('DelayTransfer','★ 保留·完整验证','两类因果输入，给出完整开发及冻结历史得分；相对 A-simple 的外推范围见区间。'),
        ('WindowModes','★ 保留·历史机制',f"4800 个系数。历史去重首帧相对 A-simple 降低 {p(gain(perlead(HELD,'WindowModes')[0],perlead(HELD,'A-simple')[0]))}；全 20 帧降幅 {p(ct(HELD,'WindowModes','A-simple')['pct'])}。"),
        ('BandRidge','★ 保留·快速筛选',f"频带直接估计在 72 窗相对去历史重拟合下降 {p(gain(spec[0]['mse'],spec[1]['mse']))}；快速权重已存档。"),
        ('Delay','★ 保留·匹配对照',f"保留观测延拓和 H，省去 KH。开发和历史去重相对 A-simple 的 MSE 降幅分别为 {p(gain(float(score(DEV,'Delay')['mse']),float(score(DEV,'A-simple')['mse'])))}、{p(gain(float(score(HELD,'Delay')['mse']),float(score(HELD,'A-simple')['mse'])))}。")]
    for r in scr:
        if r.get('mark','').startswith('★') and r['arm'].startswith('Structure'):
            retained.append((r['arm'],r['mark'],f"共同前缀 500 步后相对纯 MSE {p(r['gain_pct'])}；仅快筛。"))
    save_csv('retained_methods.csv',[dict(arm=a,mark=b,reason=c) for a,b,c in retained])
    md(table(('方法','标记','保留理由与边界'),retained))
    md('★ 按方法及证据等级标记。每个保存的步点都可复查，早期正向、后期回落和历史负向结果全部保留。')
    md('## 1–4　探索方向、数学否决、初筛与完整确认')
    md('**1．完整验证支持研究执行。** 有符号全历史时间映射、观测窗口六阶延拓、空间频带闭式直接估计、逐窗空间模态投影、局部模态机制探针、目标一致的四项归一化监督分别接受了相应成本的试验。全部推理面向当前完整残差。')
    md('令 H=W−P_prev。冻结预测 P 只发布一条轨道。延拓用 19 个已观测增量，跨所有网格位置和两个速度分量求每窗六阶最小二乘系数，谱半径超过 1 时按各滞后阶缩放。累积未来增量得到 D=W20+Σδ−P。最终 δ̂=Fθ(Z,H,KH,D)，K=C_RH(C_HH+λI)⁻¹ 只拟合 46 条训练轨迹。D、KH 均为输入通道。网络直接输出完整 R̂，一次 P+R̂。二维 FFT 与窗口模态模型是各自独立的单头对照。')
    md('**2．数学否决。** 同一历史锚点两边作差，一阶首帧误差为 e₁；二阶分别为 e₁ 和 e₂−2e₁。内部差分是 D₁e、D₂e，所以共享锚点不能提供额外的历史标签。原一阶匹配、二阶匹配与既有方向余弦关系均有前例。原平滑在真实输出处通常仍有梯度。训练张量实测见 verification.json 中的 math。纯时间重标度可逆，单独不算新增信息。全窗 KH 对受到 ±3 帧感受野限制的 CNN 改变了可达性。')
    md('**3．快速筛选支持。** 以下为固定 72 窗，同一步数匹配；闭式模型相对第 6000 步局部头的比较表示部署精度。')
    rr=[]
    for arm in ('Transfer','Delay','DelayTransfer','BandRidge','WindowModes','PatchModes'):
        rows=[r for r in scr if r['arm']==arm and (r['step']=='1000' or not r['step'])]
        r=rows[-1]
        rr.append((arm,r['step'] or '闭式',f"{float(r['mse']):.9g}",p(r['gain_pct']),p(r['first2_gain_pct']),r['tracks_won']+'/12'))
    md(table(('方法','步数','物理 MSE','相对局部','首两帧','改善轨迹'),rr))
    md(f"四折训练轨迹诊断的原始逐窗数值见 linear_oof.csv。Transfer 的 500 步相对局部 {p(matched('Transfer',500)['gain_pct'])}，1000 步为 {p(matched('Transfer',1000)['gain_pct'])}。模态 oracle 在训练上能张成的真实能量比例为 {sum(coarse['oracle']):.1%}，8×8 局部块在训练折为 {sum(patch['oracle']):.1%}。后者只拟合 {patch['windows']} 窗；可表示能量上升，实际开发 MSE 见表，oracle 使用标签，仅描述上界。")
    md('**4．完整验证支持。** 两个正式候选为 DelayTransfer（6000 步 MSE）与 WindowModes（完整训练集的闭式岭解）。Delay 另作匹配对照。WindowModes 的 Z 为 H、P−W20、W−W20 的堆叠，Z=USVᵀ；R̂=Σ A_g ZV_gV_gᵀ。固定四组秩，对当前时窗自适应投影，不假设空间平移、流体边界或被动平流。单组与去历史对照沿用同一训练准则。')
    arms=['Native','Simple-2000','A-simple','S3','B','R-local_MSE','R-endpoint_MSE','R-endpoint_J4','IB_EN','ID_TM2','AE0_EN','Delay',*formal]
    scopes=['development','development_extended','historical_test','period','period_new','period_extended','historical_unique']
    md(table(['模型']+[f"{s} ({score(s,'Native')['windows']})" for s in scopes],[[a]+[f"{float(score(s,a)['mse']):.9g}" for s in scopes] for a in arms]))
    md('## 5–6　正确历史与末端传导')
    md('完整验证采用固定权重；改变 H 时按定义重算 KH 和空间子空间。错配供体必须同 Re、异轨迹、起点不晚于目标起点。优先最近起点，同样距离时优先训练供体。原始观测与已发布 P 均不变。')
    for arm in formal:
        md(f"**5．历史作用（完整验证支持干预测量）。{arm}**：完整开发正确相对错配 {describe(history(DEV,arm,'same_Re_other_track'))}，历史去重为 {describe(history(HELD,arm,'same_Re_other_track'))}，后者覆盖 {history(HELD,arm,'same_Re_other_track')['windows']} 窗。对零历史的历史去重差为 {describe(history(HELD,arm,'zero'))}。")
    md(f"**6．末端作用（部分支持）。** {winner} 正确历史相对掩蔽末两帧在历史去重为 {describe(history(HELD,winner,'mask_last2'))}。完整训练只改变 KH 的 DelayTransfer 对 Delay 在开发为 {describe(ct(DEV,winner,'Delay'))}，历史去重为 {describe(ct(HELD,winner,'Delay'))}。WindowModes 相对无历史重拟合的历史去重为 {describe(ct(HELD,'WindowModes','ModesNoHistory'))}。输入可达、依赖历史与相对无历史提高部署精度是三个独立检验。")
    md('## 7–8　四类结构与统一监督')
    md('原始 MAG 对八邻域的无向边取相邻速度模长差平方；DIR 取合格相邻方向的 1−cos，真残差模长阈值 0.05、单位化下限 0.01；VEL 与 ACC 分别取窗内一阶与二阶向量差分平方，19 和 18 个位置。所有量先按训练残差 RMS 缩放。已有最终速度场与跨重启残差的无条件平滑在旧队列会带来偏差。')
    md('**7．分项为部分支持。** 以下旧数字来自已经签署的端点完整开发单项及逐项移除。新梯度余弦是来自共同前缀一个预定批次的参数梯度，与 MSE 同向为正。新结构度量中的空间模差保留符号，方向比较两条邻边的软余弦，一阶及二阶量都明确使用真实变化匹配。')
    md(table(('维度','旧单项 vs MSE','旧移除 vs J4','新损失与 MSE 梯度余弦','解释范围'),[(k,v,drop,f"{auxcal['cosine'][k]:+.3f}",note) for k,v,drop,note in [
        ('MAG','+0.439%','+0.131%','空间幅值关系有弱正向旧点估计；新空间组联合改变 MAG、DIR。'),('DIR','−0.041%','+0.223%','旧联合删除方向有益；新角度关系的单项精度仍待验证。'),
        ('VEL','+0.487%','−0.081%','旧联合保留速度有益；新的目标匹配定义及作用须单列。'),('ACC','+0.323%','+0.150%','旧联合删除加速度有益；新时间组与 VEL 共用短对照。')]]))
    md('**8．统一表达（数学支持，精度仅快筛）。** 以 φ 表示真实空间模差、软方向余弦、时间一阶和二阶差分，最小化 ||φ(r̂)−φ(r)||²/(s²+||φ(r)||²)。s² 用固定训练位置估计；标签只用于训练。各项在真值处的值和梯度均为零。时间部分等价于目标相关加权差分误差，空间特征具有非线性。每项在共同前缀设定梯度范数约为 MSE 的 0.025。')
    md(table(('500 次新增更新','72 窗 MSE','vs 匹配纯 MSE','MAG 匹配','DIR 匹配','VEL 匹配','ACC 匹配'),[
        (r['arm'],f"{r['mse']:.9g}",p(auxgain(r)),*(f'{r[k]:.5g}' for k in ('MAG','DIR','VEL','ACC'))) for r in aux]))
    md('各分支复用 Delay 同一 1000 步的模型、AdamW、采样表和调度器。四项归一化匹配指标与物理精度可分开比较；短分支没有参与正式历史选择。')
    md('## 9–12　内积、正式精度、旧系统及迁移')
    for scope in (DEV,HELD):
        rows=[]
        for arm in ['A-simple','Delay',*formal]:
            m=score(scope,arm)
            rows.append((arm,*(f"{float(m[k]):.7g}" for k in ('C','U','G','alignment','amplitude_ratio'))))
        md('**9．完整验证支持。** '+scope+' 的有效内积和修正能量如下。物理单位，收益 G=2C−U=MSE(Native)−MSE(修正)。')
        md(table(('模型','C','U','G','方向余弦','相对幅度'),rows))
    a,b=(score(HELD,k) for k in (winner,'A-simple'))
    md(f"历史去重相对 A-simple 的有效内积贡献差 2ΔC={2*(float(a['C'])-float(b['C'])):+.4g}，能量差 ΔU={float(a['U'])-float(b['U']):+.4g}。")
    md(f"**10．简单模型（完整验证支持对比）。** {winner} 开发 {gains(DEV,winner)}；历史去重 {gains(HELD,winner)}。正号均表示相对该参照的原尺度 MSE 下降。")
    md(f"**11．旧复杂体系（完整验证支持对比）。** 历史去重相对 IB_EN 为 {describe(ct(HELD,winner,'IB_EN'))}，相对 ID_TM2 为 {describe(ct(HELD,winner,'ID_TM2'))}，相对 AE0_EN 为 {describe(ct(HELD,winner,'AE0_EN'))}。三个旧模型仅复用冻结评分。")
    md(f"**12．早期帧与工况（部分支持）。** 首两帧聚合后相对 A-simple，开发为 {p(early(DEV,winner,'A-simple'))}，历史去重为 {p(early(HELD,winner,'A-simple'))}。工况优先级 8863、25482；主候选完整开发相对 A-simple 的降幅未超过预登记的 1% 门槛，两项隔离复验均未启动。未接触的合法独立轨迹为零。原开发与历史上的 Re 分组仅代表观察性迁移。")
    md(table(('lead','开发 vs Native','开发 vs A-simple','历史去重 vs Native','历史去重 vs A-simple','历史去重 WindowModes vs A-simple'),[(str(t+1),*[p(gain(perlead(sc,arm)[t],perlead(sc,ct0)[t])) for sc,arm,ct0 in [(DEV,winner,'Native'),(DEV,winner,'A-simple'),(HELD,winner,'Native'),(HELD,winner,'A-simple'),(HELD,'WindowModes','A-simple')]]) for t in range(20)]))
    md('## 13–15　成本、下一步与停止条件')
    refpairs=[]
    for sc in (DEV,HELD):
        tr={arm:{r['trajectory']:float(r['mse']) for r in tracks if r['split']==sc and r['arm']==arm} for arm in ('Delay','A-simple')}
        names=sorted(tr['Delay'])
        result=paired(*(np.array([tr[a][k] for k in names]) for a in ('Delay','A-simple')))
        refpairs.append(sc+' '+describe(result))
    md('作为另外训练的机制对照，Delay 相对 A-simple 的轨迹配对结果为 '+'；'.join(refpairs)+'。它在整窗点估计上好于已选中的 DelayTransfer。冻结选择限定于已登记的两种正式候选，对照未参与重新选模。现有证据不足以支持用新方法替换同宽基线，也不支持根据本轮逐帧结果组合多个预测头。')
    md('**13．简洁性（完整验证支持）。** 历史源 H 在正式方法中可用，CNN 仍为三层 width32；窗口模态方法为一个闭式读出。下表来自同一 A100，batch=1、缓存 Native、3 次热身后 20 次同步测量，包含特征构造和单头预测。CNN 表中为网络参数，DelayTransfer 另存训练确定的 400 个 K 系数。')
    md(table(('方法','头参数或系数','中位 ms','P90 ms'),[(r['arm'],r['parameters'],f"{float(r['feature_and_head_ms']):.3f}",f"{float(r['p90_ms']):.3f}") for r in cost]))
    md('**14．下一步（部分支持）。** 保留能辨别历史贡献的 WindowModes 低秩投影及 DelayTransfer 直接头。先在新轨迹上锁定比较含 KH 与仅有 H 的延拓模型；用同一部署路径比较错误历史、末两帧遮蔽和正确历史。把重复历史队列上的成绩视作研究证据。')
    md('**15．应停止（未支持）。** 停止把同锚差分重新命名为历史传导、把历史末帧残差硬传给当前首帧，以及继续围绕本轮小幅短时收益搜索细权重。局部模态的 oracle 只用于估算投影能力。')
    md('## 时间、审计与复现')
    md(f"此次更新合计 {sum(int(r['updates']) for r in fit)}，上限 24000；正式新方法两种（一个 CNN 与一个闭式算子），另有匹配控制。训练循环计时总和 {budget['training_loop_seconds']/60:.2f} 分钟，含设备训练、快筛和检查点写入；并发区间可重叠。闭式解使用正规方程，新增优化器更新 0。原始实验从 {budget['start_utc']} 起算，至本次报告写入共 {budget['wall_to_report_seconds']/60:.1f} 分钟。原始时长与缓存恢复口径见 experiment_budget.json。")
    if (OUT/'independent_replay.json').exists():
        replay=read_json(OUT/'independent_replay.json')
        max_field=max(r['max_field_difference'] for r in replay['cpu_forward'])
        md(f"独立数值复算按 46 条训练轨迹重新估计 K，系数最大差 {replay['training_kernel_max_error']:.2g}。24 个来自不同开发和历史轨迹的例子用独立 NumPy 递推与 FP64 CPU 卷积复算，残差场最大差 {max_field:.2g}。全部正式得分、逐帧和历史干预在临时目录重放，数值差见 independent_replay.json。实际重新发布了相邻两窗的 Native，每次均记录 99、66、33、0。")
    md('轨迹先聚合，再计算相对改善。95% 区间为 10000 次原轨迹配对 bootstrap，单训练 seed42，12 条开发与 12 条历史轨迹。开发选择及多重比较会影响不确定度；历史 24/96/48/168 队列重叠，去重 264 仍为历史队列。跨窗时间相邻，预测步距从 20 重启为 1。当前未来真值在预测路径中不可见。')
    md('完整实现与复现见 [REPRODUCE.md](REPRODUCE.md)。[全部逐帧](leads.csv) · [配对区间](contrasts.csv) · [历史干预](history_interventions.csv) · [保留清单](retained_methods.csv) · [快速筛选](screening_results.csv) · [冻结文件](FROZEN.json) · [八张实验图](../../.User/corrector_autonomous_exploration)')
    (OUT/'DECISION_REPORT.md').write_text('\n\n'.join(paragraphs)+'\n')
