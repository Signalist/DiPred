"""Preserve trial-level evidence and the specific reason a sub-target method is starred."""
from datetime import datetime,timezone
from .common import (OUT,CACHE,ROOT,atomic_json,read_csv,read_json,save_csv,sha)
from . import modes,spectral


def gain(a,b):
    return 100*(1-a/b)


def build():
    controls=read_json(CACHE/'controls.json')
    runs=read_json(CACHE/'fit_log.json')
    aux=read_json(OUT/'auxiliary.json')['rows']
    assert len(aux)==4
    screens=[]
    stars={'DelayTransfer':'★ 保留·正式候选','Delay':'★ 保留·匹配对照','WindowModes':'★ 保留·历史机制',
           'BandRidge':'★ 保留·快速筛选'}
    for name,rec in controls.items():
        screens.append({k:v for k,v in rec.items() if k!='tracks'})
    def capture(r,ctrl,baseline,stage,tag=None):
        arm=r['arm']
        tr=r['tracks']
        row={k:r[k] for k in ('arm','step','mse','first_two','early','middle','late','path','sha256') if k in r}
        row.update(baseline=baseline,baseline_mse=ctrl['mse'],gain_pct=gain(r['mse'],ctrl['mse']),
                   first2_gain_pct=gain(r['first_two'],ctrl['first_two']),tracks_won=sum(tr[f]<ctrl['tracks'][f] for f in tr),
                   tracks=len(tr),stage=stage,mark=tag if tag is not None else stars.get(arm,'存档'),reused=False)
        screens.append(row)
    for name,r in runs.items():
        if r['rows'][0]['scope']!='main':
            continue
        for row in r['rows']:
            capture(row,controls['R-local_MSE_'+str(row['step'])],'R-local_MSE','72窗匹配步数')
    spectra=read_json(OUT/'spectral_screening.json')['rows']
    modal=read_json(OUT/'modes_screening.json')['rows']
    for row in spectra+modal:
        capture(row,controls['R-local_MSE_6000'],'R-local_MSE@6000','72窗闭式筛选（训练算法不同）')
    patch=read_json(OUT/'patch_screening.json')
    row=dict(patch['rows'][1],arm='PatchModes')
    capture(row,controls['R-local_MSE_6000'],'R-local_MSE@6000','72窗机制检查（只用训练首折补集）',
            '★ 保留·机制快筛' if row['mse']<modal[0]['mse'] else '存档')
    auxctl=aux[0]
    for r in aux:
        eligible=gain(r['mse'],auxctl['mse'])>=.2 and sum(r['tracks'][f]<auxctl['tracks'][f] for f in r['tracks'])>=7
        capture(r,auxctl,'Structure-MSE','72窗共同1000步后加500步','★ 保留·损失快筛' if eligible else '存档')
    save_csv('screening_results.csv',screens)
    specs=[
        ('Transfer','F(Z,H,KH), K=C_RH(C_HH+λI)^−1','局部 CNN 无法读取远端历史。用训练数据估计全部有符号跨 lead 关联。','旧 Last/Reverse 替换或重排索引；K 是固定全窗训练统计，H 原样保留。','同一步局部 MSE、四折留轨。若多数轨迹及整窗不改善，停止。','400 个固定系数；CNN 参数不增。'),
        ('Delay','F(Z,H,D), D=W20−P+累积的观测增量延拓','重启后当前预测的速度变化可用发布前观测建模。','原端点显式取末帧及趋势，未从窗口估计稳定递推。','与同一步局部及 DelayTransfer 比较。若收益集中个别轨迹，限制结论。','每窗六阶小解；单个 CNN 输出。'),
        ('DelayTransfer','F(Z,H,KH,D)','试验观测运动与跨 lead 历史误差是否互补。','前两方向与原时序槽互补。','相同权重预算的 Delay、局部模型、正确和错配历史。','三层 width32，不增加 CNN 宽度，另有固定 K。'),
        ('BandRidge','R̂=irFFT[A_band FFT(H,P−W20,DCT6(W−W20))]','全域频带与速度场关系可能不同。','单一训练核或局部时间卷积在空间上受限。','单频带、去历史重拟合、固定 72 窗。','7 组共享复矩阵，两个速度分量共享；无 CNN。'),
        ('WindowModes','R̂=Σ A_g ZV_gV_gᵀ, Z=USVᵀ','固定 Fourier 分组不能适应每窗流场与历史误差子空间。','BandRidge 快筛带历史优于不带历史，提示条件化分组值得检验。','单组、去历史重拟合、错配历史，完整开发与冻结历史。','4×60×20 个实数；直接输出整窗。'),
        ('PatchModes','在 8×8 网格块上共享 WindowModes 读出','检查全域空间张成对可预测能量的限制。','训练 oracle 只约覆盖全局残差能量的 46%。','训练首折轨迹、相同开发 72 窗；训练样本量与主模型不同。','4800 个实数，共享局部矩阵。'),
        ('Structure','MSE+Σ λ_j mean(||φ_j(r)−φ_j(y)||²/(s_j²+||φ_j(y)||²))','无条件压制真实变化会移动监督目标，四项应比较真实结构。','旧 DIR 关系、TM1/TM2 已有；新增部分是统一的标签能量归一化及固定梯度标定。','MSE、空间、时间和联合，同一前缀、步数和样本。','训练专用；预测代码相同。'),
        ('AnchorCancel','Δ([h,r̂])−Δ([h,r])=Δ([0,r̂−r])','检查共享历史锚点是否真的监督传导。','相同锚点线性抵消；一阶边界只重加权首帧，二阶涉及首两帧。','解析恒等式与全张量数值梯度。','零更新，否决为历史传导创新。')]
    items=[]
    for name,formula,why,old,ctrl,cost in specs:
        hits=[r for r in screens if r['arm']==name or (name=='Structure' and r['arm'].startswith('Structure-'))]
        item=dict(idea_id=name,definition=formula,reason=why,existing_evidence=old,expected_benefit=why,
                  necessary_control_and_falsification=ctrl,complexity=cost,
                  updates=2000 if name=='Structure' else runs.get(name,{}).get('updates',0),
                  direct_full_residual=True,history_input='原始 H 保留，机制对照除外',
                  evidence=[{k:r[k] for k in ('arm','step','stage','gain_pct','tracks_won','mark') if k in r} for r in hits],
                  promotion={'DelayTransfer':'完整开发选定，进入冻结历史','Delay':'纯 MSE 机制对照，完整匹配',
                    'WindowModes':'正式第二候选，闭式收敛并进入历史','Transfer':'独立时间映射早期收益未保持',
                    'BandRidge':'保留闭式权重；快筛由 WindowModes 胜出','PatchModes':'保留诊断权重，只用部分训练轨迹',
                    'Structure':'四组短分支，未晋级','AnchorCancel':'解析否决，零更新'}[name])
        items.append(item)
    atomic_json(OUT/'idea_registry.json',items)
    log=['# 自主探索记录','','时间顺序依据协议、训练输出和开发冻结文件。历史评价之前确定候选。★ 标明值得保留的证据及适用范围。','']
    for i in items:
        log+=['## '+i['idea_id'],'',i['definition'],'',i['reason']+' '+i['necessary_control_and_falsification'],'',
              i['promotion']+'。实际新增更新 '+str(i['updates'])+'。','']
    log+=['快速筛选逐点改善和轨迹覆盖见 [screening_results.csv](screening_results.csv)。同一 Delay 第 1000 步完整状态接出损失对照。为保存 BandRidge 的实际权重，使用相同训练身份复算了闭式解；没有新增优化器更新。局部模态试算首次遇到批量 cuSOLVER 错误，改用同一实对称 Gram 矩阵的 CPU LAPACK 分解，保留失败成本。','']
    (OUT/'exploration_log.md').write_text('\n'.join(log))


if __name__=='__main__':
    build()
