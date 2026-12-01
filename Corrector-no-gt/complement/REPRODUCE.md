# 复现

在仓库的 Corrector-no-gt 下执行 `source env.sh`。数据沿用 long_piv 的 RealPDE/PIV Arrow 文件和原 NACA HDF5。环境变量 DIPRED_DATA_ROOT 及 DIPRED_SOURCE_ROOT 可指向已有原始资料，COMPLEMENT_CACHE 可改变本轮缓存位置。原始速度场不随仓库分发。生产预测只接收形状为 N × 2 × 20 × 32 × 64 的无量纲或原测量单位 float32 数组，同一数据源保持相同单位和采样间隔。检查点和模型均在 CUDA 上运行。

## 来源准备和训练

```bash
python -m complement.data ledger station_fit station_dev forced_fit forced_dev
python -m complement.references station forced backbones
python -m complement.oscillator station forced
python -m complement.handoff
python -m complement.smooth
python -m complement.controls schedules forced
for domain in station forced; do
  python -m complement.wide "$domain"
  python -m complement.residual "$domain"
  python -m complement.controls orderless "$domain"
  python -m complement.forks "$domain"
  python -m complement.onpolicy "$domain"
  python -m complement.preview "$domain"
  python -m complement.preview "${domain}_open"
  python -m complement.release_value "$domain"
  python -m complement.diagnosis fit "$domain"
  python -m complement.deploy pack "$domain"
  python -m complement.audit_source "$domain"
done
for kind in airfoil dipred; do
  seeds=(7 42 109)
  if [[ $kind == dipred ]]; then seeds=(42); fi
  python -m complement.forks "$kind" --seeds "${seeds[@]}"
  python -m complement.onpolicy "$kind" --seeds "${seeds[@]}"
  python -m complement.preview "$kind" --seeds "${seeds[@]}"
  python -m complement.preview "${kind}_open" --seeds "${seeds[@]}"
done
```

精确复查发布模型可以直接读取冻结权重。重新训练写入工作区的 weights 和 results；建议在独立检出重训，避免覆盖已经登记的原始结果。确认从 results/freeze.json 读取候选、身份与指标。打开新目标前校验登记内容。

## 独立推理

```bash
python -m complement.deploy forecast station --arm pod_compact_ordered --seed 42 --horizon 1200 --input prefix.npy --output forecast.npy
python -m complement.deploy bench station
```

生产入口对静止域只载入相位参考、主干、提前量规则、16 维投影及所选单个读出，运行到交接结束后停止主干。完整研究入口 complement.rollout.Runner 另外载入各竞争方法，用于消融和联合评分。两者都只把真实观测作为初始 20 帧。时间从前缀最后一帧向前连续，物理场以两个速度分量的原尺度计算 MSE。

## 冻结确认

来源评估的原始分组、方法与运行命令如下。各方法的三种子按同一组来源 Re 排名。

```bash
python -m complement.trial station_dev station station --full --arms native reference cheap analog climate legacy fixed lead state hard smooth smoothopen open oldopen prefix mean ordered readout reversed shuffled value20 value100 valuelead support prefix_smooth withinshuffle reset
python -m complement.trial station_dev station station --label preview_dev --full --arms pod_observed pod_unordered pod_ordered pod_flip pod_meanfield pod_permute
python -m complement.trial station_dev station station --label orderless_dev --arms orderless
python -m complement.trial station_dev station station --label compact_dev --full --arms pod_compact_ordered pod_compact_observed pod_compact_unordered opod_compact_ordered opod_ordered
python -m complement.trial station_dev station station --label gated_dev --arms pod_compact_gfixed pod_compact_glead pod_compact_gstate pod_compact_frozen pod_compact_forget pod_compact_reverse
python -m complement.trial station_dev station station --label wide_dev --arms widehard widesmooth refit_fixed refit_lead refit_state published_gate
python -m complement.trial station_dev station station --label cheap_dev --arms oscillator initialmean
python -m complement.trial forced_dev forced forced --full
```

读取已发布权重、分数与清单后可直接校验和运行确认：

```bash
python -m complement.seal verify
for tag in station_middle paired_sim forced_test forced_transfer; do
  python -m complement.data "$tag"
  python -m complement.external "$tag" main
  python -m complement.external "$tag" fork
done
for tag in station_middle paired_sim; do python -m complement.external "$tag" cross; done
python -m complement.analyze
python -m complement.reporting
```

同一份受迫实测文件使用两套来源模型重复评分。数据构建用 pyarrow 读取源文件，用 area pooling 转为 32×64，并对缓存数组计算 SHA-256。COMPLEMENT_IO_WORKERS 控制并行读取的记录数，默认 3。可通过 .git 提交 950897b 验证冻结内容早于确认结果。推理入口返回实际发布的预测，额外诊断代码单独读取未来真值评分。

默认的简化部署入口按来源选择的渐进交接运行。若要复现确认时按源排名选择的算法，加 `--profile source_selected`。

```bash
python -m complement.predict --domain station --input prefix.npy --output prediction.npy --horizon 1200
python -m complement.predict --domain forced --profile source_selected --input prefix.npy --output prediction.npy
python -m complement.decision_audit
python -m complement.checks
```

追加试验的模型、阈值和新的目标身份封存在 3c67dd1。生产的可变调用路径是 complement.followup.ConditionalHandoff。源估计、校验、加载、评分和汇总命令如下。

```bash
python -m complement.stopping station
python -m complement.stopping forced
python -m complement.hindcast
python -m complement.followup verify
for tag in known_driven_ends known_driven_middle fresh_driven_sim fresh_deforming; do
  python -m complement.supplemental_cache "$tag"
  python -m complement.followup score "$tag"
done
python -m complement.stopping_report
python -m complement.stopping_cost
```

supplemental_cache 在调用共享 Arrow 加载器前核对记录身份、长度与采样间隔。首次运行冻结脚本的 data 子命令时，记录清单和元数据同时提供 dt，导致登记缓存哈希时报重复参数；保留冻结代码，另提供这个加载适配器。实际预测、选择器、阈值和队列身份均按原冻结字节校验。

## 跨项目角色与外部水槽

冻结中的 fresh 名称沿用原始配置。关于文件的较早工作区使用史，以 PROVENANCE.md 和逐记录表为准。检查相邻归档、抓取外部实验室的五个登记文件并复核结果可使用以下入口。下载器验证范围与出版者的完整 MD5，目标速度场只在登记后评分。

```bash
python -m complement.workspace_usage --forecast-runtime ../Forecast/Runtime
python -m complement.facility_data .cache/complement/independent-viv
python -m complement.facility .cache/complement/independent-viv
python -m complement.facility_report
python -m complement.mean_baseline .cache/complement/independent-viv
```

从独立 Git 快照导出所需依赖，并逐窗比较两种生产配置和追加调用策略，可运行下列命令。原始流场缓存用于制作验证前缀与真值。

```bash
python -m complement.export_check --repo "$(git rev-parse --show-toplevel)" --commit HEAD --facility-data .cache/complement/independent-viv
```

在 complement 目录运行 `sha256sum --quiet -c SHA256SUMS` 可检查发布文件。独立检出的逐窗重放收据位于 results/export_check.json，记录被检验的 Git 提交、原有 10 次生产预测及外部水槽 300 次预测的误差差异。
