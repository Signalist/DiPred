# 复现与部署

已发布模型可直接从本分支重放。研究开发的父提交为 ec98bb6b133dcb12529427b65a3f39ab00cbfaea。当前实现复用项目 Python 3.8、PyTorch 1.14.0a0、CUDA 12 和已有 A100。固定骨干及旧头随父提交，transfer180 与本研究的新权重分别保存在本地包。先核验两个包的 SHA，并按其中仓库相对路径还原至工作树。工作区的 SOURCE 需要包含原历史模型及数据；DIPRED_PARENT 可显式指定。DIPRED180_CACHE 指向含 observations 的原物理归档。PIV_ARCHIVE 指向授权的 DATASET-5PDE。IDENT180_CACHE 控制新运行缓存。正式重训应在新的版本/缓存中执行，耗时与包的归档时间可变化。

## 从发布权重重放

在仓库根目录执行。本次授权工作区的观测目录为主 DY 工作树下的 `.cache/study180/.cache/protocol180`。从主工作树可按下式设置，其他环境改成已还原的观测目录。restore 核验 81 个父权重和 63 个新权重，按清单补齐缺少的本地文件。smoke 使用仓库自带的示例在默认 A、B 部署接口上各发布九窗，并检查重置。minimal 另外需要已核验的 protocol180 观测目录，每主域取一个开发 episode，通过真实骨干和部署 API 重放所列对照。以下子 shell 的独立缓存保存物理双场与逐窗回执。

```bash
export DIPRED180_CACHE="$PWD/.cache/study180/.cache/protocol180"
python -B -m research.ident180.restore
python -B -m research.ident180.smoke
mkdir -p .cache
(
    export IDENT180_CACHE
    IDENT180_CACHE=$(mktemp -d "$PWD/.cache/ident180-demo.XXXXXX")
    python -B -m research.ident180.minimal A fit_mean --seed 42
    python -B -m research.ident180.minimal B exact --seed 42
)
```

## 独立重训与控制器

在仓库根目录取发布版本的 SHA，在新分支与新工作树执行搜索，保留原生事件与原权重。填入本地包及观测路径。以下起点包含协议与候选源码，控制器归档为空。只从发布版取复现脚本与封存说明。将 81 个父权重包核对 SHA 后按原路径解至新工作树；训练时会产生新的 63 个权重。后续重跑产生的 commit 与耗时取决于执行环境。

```bash
ident_release=$(git rev-parse HEAD)
git worktree add -b research/ident180-rerun .cache/ident180-rerun 8d6999da671ce7d3cde4aabeec79a3e4a84e350e
cd .cache/ident180-rerun
git checkout "$ident_release" -- ':(glob)research/ident180/*.py' research/ident180/protocol/CONFIRMATION.md
git commit -m 'Prepare independent replay tools'
```

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
python -m research.ident180.audit
python -m research.ident180.sources register
python -m research.ident180.pilot
python -m research.ident180.fit_runner
python -m research.ident180.anchor 42,7,109 zero,mean,last,anomaly,shuffle,full,global,edge,interior
python -m research.ident180.initial current,mean,order,mean_direct,order_direct
```

固定控制器位于原工作区 .cache/feedback-research/controller，单独使用配套 Python 3.11。实际每组 init、finish、scope、J 解析键、保护、上限和日志保存在 results/controller。复现实验前将对应节点配置设为该组基准，每个族只能有一个前台控制者。复跑控制器使用新的工作树，在研究的原始搜索提交开始，使用其归档目录为空的环境。复跑完成后以发布版中的分析脚本检查结果。设备计时不保证逐次一致。测量入口采用 `python -m research.ident180.score measure A|B|mechanism`。主参考在初始化时允许 J=1，各正式节点独立测量完整九窗。

```bash
git add -- research/ident180/results/audit.json research/ident180/results/B-pilot.json
git diff --cached --quiet || git commit -m "Record independent access audit and pilot"
for f in stats solvers parents learn anchor state; do
    python -m research.ident180.completion "$f"
done
python -m research.ident180.checks
python -m research.ident180.resources
python -m research.ident180.prior_transfer
python -m research.ident180.seal
python -m research.ident180.development
python -m research.ident180.sources decode
python -m research.ident180.real_usage
python -m research.ident180.domain_audit
for panel in outer numerical; do
    for task in A B; do
        python -m research.ident180.confirm "$task" "$panel"
        python -m research.ident180.summarize "$task" "$panel"
        python -m research.ident180.plots "$task" "$panel"
    done
    python -m research.ident180.spectrum "$panel"
    python -m research.ident180.trajectory_modes "$panel"
done
python -m research.ident180.fit_summary
python -m research.ident180.components
python -m research.ident180.tables
python -m research.ident180.evidence
python -m research.ident180.validation
python -m research.ident180.deploy
python -m research.ident180.certify
python -m research.ident180.smoke
python -m research.ident180.package bundle
python -m research.ident180.package issued
python -m research.ident180.package index
python -m research.ident180.package verify
```

## 流式接口

```python
from research.ident180.deploy import Predictor
model = Predictor("B", seed=42)
model.reset(initial_h20, dt, first_time=t0)
for k in range(9):
    native, issued = model.predict_block()
    persist(native, issued)
    end = 40 + 20*k
    model.reveal(wait_for_complete_block(k), last_frame=end, observed_through=t0+(end-1)*dt)
```

物理 float32 块形状为 [1,2,20,32,64]。A 用相同 reset、predict_block 接口只发布九窗。state() 返回当前位置、待揭示状态和当前物理历史的副本，有适应读出的模型还返回系数。调用方提供真实到达时钟、持久化和揭示，单个实例仅服务一个 episode 流。各域的原始全分量速度场和双场发布归档只存在于授权本地。完整确认缓存位于主 DY 工作树的 `.cache/ident180-work/.cache/ident180/measured`；文件相对路径及字节哈希参见 results/issued.csv。公开的逐帧四项是空间均方、校正方向项和能量项，能够按通道和位置复算全程误差。
