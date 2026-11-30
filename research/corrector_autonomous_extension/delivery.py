"""Seal the additional development results and verify the complete scoped release."""
import argparse
from collections import defaultdict
from datetime import datetime,timezone

import numpy as np
import torch
from .data import FIG,OLD,OUT,ROOT,atomic_json,previous,read_json,sha,write
from .evaluation import records
from .figures import draw
from .report import make

BASE='0b85bc5022a23139742bbf3b9fb987509a5873df'
START='2026-11-30T04:27:53+00:00'


def ledger():
    old=read_json(OLD/'experiment_budget.json')
    assert old['actual_updates']==15000
    fits={p.stem[4:]:read_json(p) for p in sorted(OUT.glob('fit_*.json'))}
    updates=sum(v['updates'] for v in fits.values())
    assert updates==9000
    elapsed=sum(v['elapsed'] for v in fits.values())
    plan=read_json(OUT/'selections.json')
    assert not plan['qualified']
    now=datetime.now(timezone.utc)
    atomic_json(OUT/'experiment_budget.json',dict(start_utc=START,report_utc=now.isoformat(),
                seconds_to_report=(now-datetime.fromisoformat(START)).total_seconds(),time_limit=None,
                inherited_updates=old['actual_updates'],additional_updates=updates,cumulative_updates=old['actual_updates']+updates,
                update_cap=24000,inherited_optimizer_configs=old['optimizer_configs'],new_optimizer_configs=len(fits),
                total_optimizer_configs=old['optimizer_configs']+len(fits),closed_form_diagnostic_variants=6,
                full_candidates_from_parent=old['formal_candidates'],new_full_training_candidates=0,
                teacher_fits=0,training_loop_seconds=elapsed,previous_training_seconds=old['training_loop_seconds'],
                training_by_arm={n:dict(updates=v['updates'],seconds=v['elapsed']) for n,v in fits.items()},
                development_cache_restore_seconds=read_json(OUT/'verification.json')['data_restore_seconds'],
                folded_probe_seconds={k:read_json(OUT/f'{k}.json')['seconds'] for k in ('probe_timing','tile_screening','wave_screening')},
                training_precision='FP32, seed42',historical_scoring=False,
                period='Elapsed wall time can overlap CPU checks, data reconstruction and separate GPU processes.'))
    write('training',[{k:z for k,z in r.items() if k!='by_track'} for v in fits.values() for r in v['rows']])


def registry():
    recs=records()
    spec=[
        ('H1','Motion','Fθ(Z,H,transport(W;v)−P)','局部 CNN 看不到随时间移动的上游扰动。','用观测配对估计块相关；图像坐标未使用物理输运假设。','同一步局部头、正/反/零位移、合法错配。','相同结构对照与方向干预都缺乏收益时否决。','真实位移特征及历史通道值得保留；未达到历史门槛。'),
        ('H2','Phase,MotionPhase','Fθ(Z,H,J_current·b_previous)','历史空间偏位可能跨发布持续。','与末帧/趋势不同，拟合历史已观测误差及上一份预测的梯度。','独立 Phase、与 Motion 合并、标签辅助偏位诊断。','能用真值拟合方向但历史系数效果弱时停止。','独立训练与联合均无大提升。'),
        ('H3','TimeChannels1,TimeChannels2','pixel_shuffle(Fθ(pixel_unshuffle([H,W−W20,P−W20,W20])))','全历史和当前全 Native 可直接交互。','打包可逆；新增建模能力来自全窗连接与空间邻域。','一倍与两倍分块、相同步数局部 MSE。','快筛改善不能迁移到全开发则限制证据。','保留早期结果，不提升为正式候选。'),
        ('H4','TileReduced,TileCenter,TileNoHistory','R̂_tile=Z L Vᵀ，rank=12','单纯同位置混合可能错过远邻与跨通道预测。','白化交叉协方差的截断解，一次线性输出。','同一首折训练补集，去邻块与去历史重拟合。','低秩解即使有历史依赖却不改善整窗，则限于机制。','保留历史依赖，跨空间收益不确定。'),
        ('H5','WaveFrame,WaveEuler,WaveNoHistory','R̂_l=IFFT(q^l B_band [q^(−t) Z_t])','波相位因窗而异，共享时间坐标可能损失相干。','q=1 精确退化；零项不是新增信息。','固定坐标及去历史版本，用相同训练折。','相位旋转并不优于固定坐标时否决相位优越假设。','支持有历史版本相对无历史，未支持引入波相位。'),
        ('H6','TimeChannelsWide','Fθ with dilations {1,2,4,8}','普通全时间头在早期显示信号，扩大空间范围。','空间权重数量及初始化全部与 TimeChannels1 相同。','同权重形状不同 dilation 与全 492 窗复核。','整窗或轨迹覆盖不能保持时停止。','早期较好，误差在完整开发回升，保留作限制证据。')]
    rows=[]
    quick_rows=previous.read_csv(OUT/'screening_results.csv')
    for id,names,formula,why,math,controls,reject,decision in spec:
        arms=names.split(',')
        rows.append(dict(idea_id=id,arms=arms,formula=formula,rationale=why,prior_evidence_or_equivalence=math,
                         expected_benefit=why,controls=controls,falsification=reject,decision=decision,
                         complexity={n:next(r['parameters'] for r in previous.read_csv(OUT/'inference_cost.csv') if r['arm']==n) for n in arms},
                         optimizer_updates=sum(read_json(OUT/f'fit_{n}.json')['updates'] for n in arms if (OUT/f'fit_{n}.json').exists()),
                         screening=[{k:r[k] for k in ('arm','step','mse','stage','gain_pct','mark')} for r in quick_rows if r['arm'] in arms],
                         outcome='未通过正式历史门槛',one_final_addition=True))
    atomic_json(OUT/'idea_registry.json',rows)
    paragraphs=['# 追加探索日志','从前轮已签署结果开始；新筛选未读取历史测试数据。']
    for row in rows:
        paragraphs.append('## '+row['idea_id']+'　'+', '.join(row['arms']))
        paragraphs.append(row['formula']+'。'+row['rationale']+' '+row['controls']+' '+row['decision']+' 新增更新 '+str(row['optimizer_updates'])+'。')
    paragraphs.extend(['## 定稿','6 个短训练配置、6 个训练首折补集闭式诊断，合计 9000 次新增优化器更新。未触发历史门槛。后续独立 CPU 与向量化数值验证只读权重。历史队列、上一轮冻结候选和已有模型均保留。'])
    (OUT/'exploration_log.md').write_text('\n\n'.join(paragraphs)+'\n')


def numerical():
    read=lambda n:previous.read_csv(OUT/(n+'.csv'))
    scores,leads,tracks=(read(n) for n in ('scores','leads','trajectories'))
    group=lambda r:(r['split'],r['arm'])
    by_lead,by_track=defaultdict(list),defaultdict(list)
    for r in leads: by_lead[group(r)].append(r)
    for r in tracks: by_track[group(r)].append(r)
    assert len(set(map(group,scores)))==len(scores)==46
    assert len(leads)==20*len(scores) and len(tracks)==12*len(scores)
    error=0.
    for r in scores:
        assert int(r['windows'])=={'development':24,'development_extended':492}[r['split']]
        key=group(r);m=float(r['mse'])
        assert sorted(int(v['lead']) for v in by_lead[key])==list(range(1,21))
        for rows in (by_lead[key],by_track[key]):
            error=max(error,abs(np.mean([float(v['mse']) for v in rows])-m))
        assert abs(float(r['native_mse'])-m-(2*float(r['C'])-float(r['U'])))<1e-14
    assert error<1e-15
    frozen=read_json(OUT/'FROZEN.json')
    for n,h in frozen['bindings'].items(): assert sha(OUT/n)==h,n
    for k in ('source','weights'):
        for n,h in frozen[k].items(): assert sha(ROOT/n)==h,n
    proof=read_json(OUT/'verification.json')
    assert proof['zero_is_native'] and proof['oracle_error']<1e-15
    assert proof['backbone_frozen'] and proof['denoising']==[99,66,33,0] and not proof['historical_opened']
    assert len(proof['numpy'])==24 and all(r['future_invariant'] and r['mse_difference']<1e-15 for r in proof['numpy'])
    assert not (OUT/'native_test.json').exists() and proof['development_baseline_replay_max']<2e-10
    assert (proof['train_windows'],proof['train_tracks'],proof['quick_windows'],proof['development_windows'])==(822,46,72,492)
    train_cases=read_json(OUT/'triplet_manifest.json')['train']['cases']
    dev_cases=read_json(OLD/'development_expansion.json')['rows']
    assert (len(train_cases),len(dev_cases))==(822,492)
    for case in train_cases+dev_cases:
        start=case['start']
        assert case['history']==[start,start+20] and case['target']==[start+20,start+40]

    recs=records()
    for r in read('training'):
        assert sha(ROOT/r['path'])==r['sha256']
        assert np.isfinite(float(r['grad'])) and np.isfinite(float(r['train_mse']))
    for arm,v in recs.items():
        if arm not in ('WaveFrame','WaveEuler','WaveNoHistory','TileReduced','TileCenter','TileNoHistory'):
            continue
        meta=read_json(OUT/('wave_screening.json' if arm.startswith('Wave') else 'tile_screening.json'))
        assert not set(meta['train_files'])&set(meta['held_files'])
        assert len(set(meta['train_files'])|set(meta['held_files']))==46 and meta['training_windows']==606
        assert v['normal_error' if arm.startswith('Wave') else 'numerical_error']<1e-9
    b=read_json(OUT/'experiment_budget.json')
    assert b['additional_updates']==9000 and b['cumulative_updates']==b['update_cap']==24000
    assert b['total_optimizer_configs']==13
    assert not read_json(OUT/'selections.json')['qualified']
    assert len(read('history_interventions'))==714
    assert set(r['arm'] for r in read('retained_methods') if r['study']=='上一轮')=={'Delay','DelayTransfer','BandRidge','WindowModes'}
    cp=read_json(OUT/'independent_replay.json'); motion=read_json(OUT/'motion_cpu_replay.json')
    assert len(cp['checks'])==2 and all(r['windows']==492 and abs(r['cpu_mse']-r['gpu_mse'])<1e-9 for r in cp['checks'])
    assert len(motion['windows'])==12 and all(abs(r['cpu_mse']-r['gpu_mse'])<1e-7 for r in motion['windows'])
    fast=read_json(OUT/'vectorized_motion.json')
    assert fast['windows']==492 and fast['parity_passed'] and fast['risk_max']<1e-8
    assert cp['synthetic']['zero_edge_no_wrap'] and cp['synthetic']['tile_inverse_exact']
    for k in ('MAG','DIR','VEL','ACC'):
        assert all(np.isfinite(float(r[k])) for r in read('structure'))
    return dict(scores=len(scores),leads=len(leads),tracks=len(tracks),max_aggregation_difference=error,
                development_numerical_replay=24,intervention_cells=714,updated_steps=9000,
                full_new_candidates=0,scored_historical_windows=0,figures_generated=4)


def generate():
    ledger()
    make()
    registry()
    draw()
    src=ROOT/'research'/OUT.name
    weights={str(p.relative_to(ROOT)):sha(p) for p in sorted((OUT/'checkpoints').glob('*.pt'))}
    code={str(p.relative_to(ROOT)):sha(p) for p in sorted(src.glob('*.py'))}
    bindings=['PROTOCOL.md','training.csv','idea_registry.json','selections.json','screening_results.csv',
              'triplet_manifest.json','native_train.json','native_development.json','native_releases_development_extended.json',
              'tile_screening.json','wave_screening.json',*(p.name for p in sorted(OUT.glob('fit_*.json')))]
    frozen=dict(parent_commit=BASE,parent_freeze=sha(OLD/'FROZEN.json'),bindings={n:sha(OUT/n) for n in bindings},
                weights=weights,source=code,seed=42,formal_candidates=[],historical_accessed=False,
                freeze_semantics='Development-only addendum sealed after development checks; no historical cohort opened.')
    atomic_json(OUT/'FROZEN.json',frozen)
    proof=numerical()
    files={str(p.relative_to(OUT)):sha(p) for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='artifact_audit.json'}
    figs={p.name:sha(p) for p in sorted(FIG.glob('*.png'))}
    assert len(figs)==4 and len(read_json(OUT/'idea_registry.json'))==6
    atomic_json(OUT/'artifact_audit.json',dict(passed=True,freeze_sha256=sha(OUT/'FROZEN.json'),
                source_files=code,files=files,figures=figs,**proof))


def verify():
    audit=read_json(OUT/'artifact_audit.json')
    assert audit['passed'] and audit['freeze_sha256']==sha(OUT/'FROZEN.json')
    for root,k in ((ROOT,'source_files'),(OUT,'files'),(FIG,'figures')):
        for p,h in audit[k].items(): assert sha(root/p)==h,p
    assert all(audit[k]==v for k,v in numerical().items())
    print('VERIFIED',audit['scores'],audit['leads'],audit['intervention_cells'],audit['updated_steps'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=('generate','verify'))
    a=p.parse_args()
    globals()[a.action]()
