"""Chinese decision and retention records drawn only from verified development results."""
from .data import OUT,OLD,previous,read_json,write

DEV='development_extended'


def table(cols,rows):
    return '\n'.join(['| '+' | '.join(cols)+' |','|'+'|'.join('---' for _ in cols)+'|',
                      *['| '+' | '.join(map(str,r))+' |' for r in rows]])


def make():
    csv=lambda n:previous.read_csv(OUT/(n+'.csv'))
    scores=csv('scores'); leads=csv('leads'); ct=csv('contrasts'); iv=csv('history_interventions')
    cost={r['arm']:r for r in csv('inference_cost')}
    structure={r['arm']:r for r in csv('structure')}
    times=csv('time_blocks')
    budget=read_json(OUT/'experiment_budget.json')
    all_records={p.stem[4:]:read_json(p) for p in sorted(OUT.glob('fit_*.json'))}
    tol=read_json(OUT/'motion_cpu_replay.json')
    fr=read_json(OUT/'selections.json')
    scope=lambda arm:next(r for r in scores if r['arm']==arm and r['split']==DEV)
    def contrast(a,b,span='all'):
        return next(r for r in ct if (r['split'],r['arm'],r['control'],r['span'])==(DEV,a,b,span))
    def hist(a,b):
        return next(r for r in iv if (r['arm'],r['condition'],r['lead'])==(a,b,'0'))
    def P(v): return f'{float(v):+.3f}%'
    def fmt(r): return f"{P(r['pct'])} [{P(r['lower_pct'])}, {P(r['upper_pct'])}]，{r['improved']}/{r['tracks']} 条轨迹"
    def lead(a):
        return [float(r['mse']) for r in sorted((r for r in leads if r['arm']==a and r['split']==DEV),key=lambda r:int(r['lead']))]
    def g(x,y): return 100*(1-float(x)/float(y))
    best=min(fr['rows'],key=lambda r:float(scope(r['arm'])['mse']))['arm']
    assert best=='Motion'
    new=[dict(arm='Motion',mark='★ 保留·开发整窗',basis='对相同步数局部头 '+fmt(contrast('Motion','Local-2000'))+'；对 A-simple '+fmt(contrast('Motion','A-simple'))+'。'),
         dict(arm='TimeChannelsWide',mark='★ 保留·快筛与负对照',basis='1000 步快筛对局部头 '+P(all_records['TimeChannelsWide']['rows'][2]['gain_pct'])+
              '；完整开发 2000 步对 A-simple '+P(contrast('TimeChannelsWide','A-simple')['pct'])+'，记录早期收益回落。'),
         dict(arm='TileReduced',mark='★ 保留·历史机制',basis='正确历史对同 Re 异轨错配 '+fmt(hist('TileReduced','same_Re_other_track'))+
              '；对重新拟合的无历史头 '+fmt(contrast('TileReduced','TileNoHistory'))+'。'),
         dict(arm='WaveFrame',mark='★ 保留·历史机制',basis='相对无历史重拟合 '+fmt(contrast('WaveFrame','WaveNoHistory'))+'；对无相位旋转的 WaveEuler '+fmt(contrast('WaveFrame','WaveEuler'))+'。')]
    parent=[dict(arm=r['arm'],mark=r['mark'],basis=r['reason'],study='上一轮') for r in previous.read_csv(OLD/'retained_methods.csv')]
    new=[dict(r,study='本次') for r in new]
    write('retained_methods',new+parent)
    screening=[]
    for arm,rec in all_records.items():
        for r in rec['rows']:
            screening.append(dict(arm=arm,step=r['step'],mse=r['mse'],reference='同一步 R-local_MSE',reference_mse=r['reference'],
                         gain_pct=r['gain_pct'],tracks_won=r['tracks_won'],first_two=r['first_two'],early=r['early'],middle=r['middle'],late=r['late'],
                         stage='72窗短训练',mark=next((v['mark'] for v in new if v['arm']==arm),'存档'),sha256=r['sha256']))
    for family in ('tile','wave'):
        for r in read_json(OUT/(family+'_screening.json'))['rows']:
            screening.append(dict(arm=r['arm'],step=0,mse=r['mse'],first_two=r['first_two'],stage=r['split']+' 闭式训练首折补集',
                             mark=next((v['mark'] for v in new if v['arm']==r['arm']),'存档'),sha256=r['sha256']))
    write('screening_results',screening)
    paragraphs=[]
    md=paragraphs.append
    md('# 单阶段跨窗口残差预测：取消时限后的追加探索')
    md(f"**没有达到整窗物理 MSE 降低 50% 的目标。** 新方法中整窗最优的是 Motion，492 开发窗 MSE 为 {float(scope('Motion')['mse']):.9g}。相对原始 Simple-2000 为 {fmt(contrast('Motion','Simple-2000'))}，相对同宽 A-simple 为 {fmt(contrast('Motion','A-simple'))}。同一步数局部 MSE 头的比较为 {fmt(contrast('Motion','Local-2000'))}。未达到预先规定的历史验证门槛，本次新增候选只有开发证据。")
    md('## ★ 保留清单')
    md(table(('方法','特殊标记','证据与限制'),[(r['arm'],r['mark'],r['basis']) for r in new]))
    md('上轮 Delay、DelayTransfer、WindowModes、BandRidge 的权重与标记继续保留。两轮证据分列于 [retained_methods.csv](retained_methods.csv)。')
    md('## 六个假设与判据')
    md('所有新头都只预测当前完整残差，最终按 P+R̂ 发布。推理始终使用已发布的 Native 及上一窗已经到达的真实观测。一个零噪声路径、四次去噪，α=1。冻结主干、历史输入及数据身份沿用上一轮审计。')
    md('1. **图样位移（开发支持）。** 在上一窗相隔两帧的 18 对速度图上，用 9×9 局部归一化互相关估计每处二维位移。回溯位置读取末帧的扰动，将延拓观测与当前 Native 的差放入单个 CNN，完整 H 同时输入。所有 46 条训练轨迹的网格与时标见 training_geometry.csv。估计量的单位为网格/帧，文件缺少显式物理单位属性。对矩形视野以外的扰动补零。它是图像特征模型，没有将预测误差视作被动输运量。')
    md('2. **历史预测偏位（未支持为主方向）。** 以历史 Native 去时间均值的两向梯度拟合 H 的重复偏位，再作用于当前 Native 梯度。可见历史与当前不可见误差的完美对应是不同条件。实际训练结果见表，标签辅助探针不计入候选。')
    md('3. **全部时刻展开与可逆空间分块（快筛支持，迁移有限）。** 将 H、W−W20、P−W20 的 20 帧与 W20 输入三层 1×1、5×5、1×1 卷积。TimeChannels2 还将 2×2 空间相位重排至通道，可逆打包本身不增加信息。')
    md('4. **低秩空间混合（部分支持）。** 在 4×4 小块上学习秩 12 的单一整窗残差算子，长短空间邻域、全 20 帧及两个分量可交互。对照为中心块和去历史版本。岭正规方程的白化交叉协方差作秩 12 截断，是同一矩阵的因式分解。')
    md('5. **逐窗波动相位（相位假设未支持）。** 以已观测窗的复相位增量 q 对全部过去及未来发布时间坐标解调，频带共享岭算子一次输出残差再旋回。若 q=1 与普通频带估计严格相同。加入历史的收益和旋转本身的作用可分别检验。')
    md('6. **同参数扩大空间范围（快筛支持，整窗未确认）。** 将相同 32 个 5×5 卷积核的输出按 1/2/4/8 四组 dilation 求值，所有输入、种子、权重形状与普通时间通道头相同。扩大范围和稀疏采样同时发生，固定权重正确历史的贡献亦有独立对照。')
    probe={r['method']:r for r in csv('motion_probe_summary')}
    md(f"**训练侧数学与数值诊断。** 固定零位移、正确位移、反位移单独替代预测时的 MSE 为 {float(probe['zero_displacement']['mse']):.7g}、{float(probe['motion']['mse']):.7g}、{float(probe['motion_reverse']['mse']):.7g}。历史偏位特征对留轨线性诊断的 MSE 降幅为 {P(g(probe['phase']['diagnostic_oof_scalar_risk'],probe['zero']['mse']))}。允许看当前真值拟合偏位的诊断为 {P(g(probe['privileged_phase']['mse'],probe['zero']['mse']))}；这个有标签的数值仅描述当前二参数方法。归一化标量只在训练折诊断中估计，正式推理强度始终 1。")
    md('## 匹配步数、完整开发集与时段')
    rows=[]
    for arm in all_records:
        r=all_records[arm]['rows'][-1]
        c=contrast(arm,'A-simple'); l=contrast(arm,'Local-'+str(r['step']))
        rows.append((arm,r['step'],P(r['gain_pct']),P(l['pct']),float(scope(arm)['mse']),P(c['pct']),c['improved']+'/12'))
    md(table(('短训练配置','步数','72窗对同一步局部','492窗对同一步局部','492窗 MSE','对 A-simple','改善轨迹'),[[*r[:4],f'{r[4]:.9g}',*r[5:]] for r in rows]))
    analog=('TileReduced','TileCenter','TileNoHistory','WaveFrame','WaveEuler','WaveNoHistory')
    md(table(('闭式配置','首折补集窗','完整开发 MSE','对 A-simple','首两帧对 A-simple'),[(a,read_json(OUT/('tile_screening.json' if a.startswith('Tile') else 'wave_screening.json'))['training_windows'],
            f"{float(scope(a)['mse']):.9g}",P(contrast(a,'A-simple')['pct']),P(contrast(a,'A-simple','first_two')['pct'])) for a in analog]))
    md('以下所有百分比均在聚合物理 MSE 后计算。前轮公开历史结果只用来说明上轮终点，两轮开发与历史都有明确的证据范围。')
    ref=['Native','Simple-2000','A-simple','S3','B','R-endpoint_J4','DelayTransfer','Motion']
    md(table(('参照/候选','原开发24窗','扩展开发492窗'),[(a,*[f"{float(next(r['mse'] for r in scores if r['split']==sc and r['arm']==a)):.9g}" for sc in ('development',DEV)]) for a in ref]))
    md(table(('Motion 所在时段','窗口内轨迹等权 MSE','对同一时段 A-simple'),[(r['block'],f"{float(r['mse']):.8g}",P(g(r['mse'],next(o['mse'] for o in times if o['arm']=='A-simple' and o['block']==r['block'] and o['split']==DEV)))) for r in times if r['arm']=='Motion' and r['split']==DEV]))
    md('## 正确历史、首帧和四类结构')
    md('按从 0 开始的帧号，历史窗 [s, s+20) 与目标窗 [s+20, s+40) 共用同一轨迹和空间网格。历史末帧 s+19 与目标首帧 s+20 恰好相隔一次采样。训练示例 10125_0.h5 的第 219、220 帧时间坐标分别为 4.46、4.48。下窗 lead 1 在发布时尚未观测；上一窗末帧真值可作为边界锚点。审计核对了 822 个训练窗和 492 个开发窗的起止帧。')
    md('对同一组冻结网络权重，改变 H 后重算所有 H 派生通道。供体同 Re、异轨迹、已到达的起点，见干预表的覆盖数。对以下百分比，正值为正确输入优于干预。')
    md(table(('方法','干预','全窗降幅与轨迹置信区间'),[(a,t,fmt(hist(a,t))) for a,t in [('Motion','same_Re_other_track'),('Motion','mask_last2'),('Motion','motion_zero'),('Motion','motion_reverse'),
                        ('TimeChannelsWide','same_Re_other_track'),('TileReduced','same_Re_other_track'),('WaveFrame','same_Re_other_track')]]))
    md('Motion 的正确图样位移优于同权重零位移和反位移，有助于解释模型如何使用图样。错配退化本身不足以证明重新训练的有历史模型一定胜过无历史模型。TileReduced 和 WaveFrame 的匹配去历史拟合另列于 contrasts.csv。')
    md(table(('方法','C','U','G=2C−U','方向余弦','相对幅度'),[(a,*[f"{float(scope(a)[k]):.6g}" for k in ('C','U','G','alignment','amplitude_ratio')]) for a in ['A-simple','R-local_MSE','Motion','TimeChannelsWide','TileReduced','WaveFrame']]))
    md(table(('完整开发空间/时间关系误差','MAG','DIR','VEL','ACC'),[(a,*[f"{float(structure[a][k]):.6g}" for k in ('MAG','DIR','VEL','ACC')]) for a in ['R-local_MSE','Motion','TimeChannelsWide','TileReduced','WaveFrame']]))
    md('MAG 是有符号邻点向量模长差的匹配误差，DIR 是有效邻边的软方向余弦差，VEL、ACC 是窗内一阶与二阶变化匹配的误差。四项作为机制诊断，训练目标仍为纯 MSE。四项训练约束的因果归因限于上轮共同前缀的空间、时间及完全联合短分支。边界真实变化与预测变化均在 structure.csv，四项不会因平滑度下降自动获得正面精度结论。')
    a,b=lead('Motion'),lead('A-simple'); baseline=lead('Local-2000')
    md(table(('lead','Motion 物理 MSE','对 A-simple','对同一步局部','TimeChannelsWide 对 A-simple'),[(i+1,f'{a[i]:.8g}',P(g(a[i],b[i])),P(g(a[i],baseline[i])),P(g(lead('TimeChannelsWide')[i],b[i]))) for i in range(20)]))
    md(f"若仅将 A-simple 的首两帧误差全部消除，并保持其余帧不变，整窗上限是 {100*sum(b[:2])/sum(b):.2f}% 的开发降幅。仅靠改善边界帧无法达到 50%。")
    md('## 预算、复杂度、发布条件与结论')
    md(table(('方法','头参数/自由系数','特征与头中位 ms'),[(a,cost[a]['parameters'],f"{float(cost[a]['feature_head_ms']):.3f}") for a in ['Motion','Phase','TimeChannels1','TimeChannelsWide','TileReduced','WaveFrame']]))
    md(f"追加优化器更新 {budget['additional_updates']}，两轮累计 {budget['cumulative_updates']}。追加 GPU 训练循环墙钟合计 {budget['training_loop_seconds']/60:.2f} 分钟，包括该循环内的快筛和写盘；缓存恢复与闭式计算分开记录。取消了时限；新增配置没有进行 6000 步完整训练。计算预算覆盖必要对照。")
    md(f"12 种新配置均在相同完整开发集复评。CPU NumPy/SciPy 重建位移、绝对网格插值和 FP64 CNN，对 Motion 每轨迹 1 窗独立复算，残差场最大绝对差 {max(float(r['field_max']) for r in tol['windows']):.3g}。另两种时间通道头各有 492 窗 CPU 独立复算。10000 次按轨迹配对 bootstrap，12 条开发轨迹、单种子，多个比较未经多重校正。")
    opt=read_json(OUT/'vectorized_motion.json')
    md(f"**工程保留。** 将 Motion 的 117 个偏移相关值用批量矩阵乘法并行计算，冻结权重原样使用。A100、batch=1 的 21 次交错计时中，原实现中位 {opt['ms']['original']:.2f} ms，新实现 {opt['ms']['vector']:.2f} ms，加速 {opt['speedup']:.2f} 倍。492 窗的单窗 MSE 最大绝对差 {opt['risk_max']:.3g}，输出场最大绝对差 {opt['field_max']:.3g}；FP32 归约顺序会有数值差异。正文精度使用原实现。")
    md('**决策。** 保留 Motion 作为可解释的短训练单头及运动干预证据。当前开发降幅远离 50%，对训练充分的同宽基线区间跨零。全时间展开的快筛收益未稳定迁移，相关相位旋转未优于同设计固定坐标。定稿前已耗尽原定更新额度。若另开研究，最有辨别力的验证是锁定位移估计和误差口径，在新的合法轨迹检查中后段的图样可预测性。')
    md('按事先登记的门槛，需对两种简单基线均降低至少 20% 且各有 8/12 条轨迹改善，才开放新增候选的历史评价。通过数为零。没有开展新历史、独立确认或 Re 留出训练。上一轮正式历史与本次开发结果请分开引用。')
    md('[完整逐帧表](leads.csv) · [特殊保留清单](retained_methods.csv) · [各轨迹及区间](contrasts.csv) · [图表](../../.User/corrector_autonomous_extension) · [复现命令](REPRODUCE.md) · [前轮正式报告](../corrector_autonomous_exploration/DECISION_REPORT.md)')
    (OUT/'DECISION_REPORT.md').write_text('\n\n'.join(paragraphs)+'\n')
