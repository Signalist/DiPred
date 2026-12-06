# 单轨迹中间去噪状态的独立预测价值

同一个纯历史预测 H 上，显式输入中间去噪状态未超过等容量最终预测组。900步时整窗物理 MSE 高 **1.29%**，1,800步时高 **2.28%**。在训练好的最终预测之上继续学习残差，阶段组仍比同预算最终预测组高 **0.84%**。本期证据限制的是所测试的场表示和适配器。[起始登记](PROTOCOL.md) · [等预算复查](BUDGET_PROTOCOL.md) · [同一最终中心上的补充实验](ADDITION_PROTOCOL.md)

## 同一基准和实际物理量

H 固定为既有独立纯历史1,800步预测。非历史臂都给当前20帧观测、同次原生预测 b、匹配七候选及既有强直接的物理预测 v。强直接的原始发行过程已使用其合法内部阶段表示。因此本轮检验把**额外的显式阶段图**加入同等神经头能否进一步改善既有点预测。所有处理共享输出解码参数数目，最终预测对照保留可训练的分支，并接收从 b、v、H 产生的三个非零视图。观测内辅助预测只提供相同的合法前缀和预测位置提示，短回测误差值从新分支屏蔽，各组共用相同 H。

模型从零修正出发，训练2,199个源拟合窗口。源验证372个窗口、63个原始文件、11个域–时距单元。原实测材料的959个含原始阶段量的窗口直接读取原归档。原来未保存阶段的1,612个数值窗口各按原单轨迹和四步设置重放一次，共6,448步。重放得到的原生物理预报和旧缓存逐值相等。没有把重放结果与原样本预测做跨轨迹集成。门控权重与物理帧时间和采样步骤分别记载。[源身份与真实物理哈希](sim_validation_stage_receipt.csv.gz) · [训练配对及步数](stage_42_900_identity.json)

| 同一基准的处理 | 900步相对固定 H | 1,800步相对固定 H | 900步相对固定最终组 |
|---|---:|---:|---:|
| 对齐的三个去噪阶段 | +4.81% | +6.08% | +1.96% |
| 同容量最终预测组 | +6.02% | +8.17% | +2.77% |
| 仅末阶段对照 | +4.71% | +6.01% | +1.93% |
| 三阶段空间错位 | +4.78% | +6.08% | +1.94% |
| 无主干重训 | +2.76% | +8.32% | — |

每格按原始文件等权后，在11个源域–时距单元做风险比的几何平均。900步阶段组比最终预测组的去均动态 MSE 高 **1.52%**，1,800步高 **2.31%**。普通数值圆柱倍率1/2在900步额外阶段组的动态误差分别高 **3.92% / 9.36%**。原实测900步阶段组的整窗比最终组改善 **1.00%**，但错位对照也相近，延长预算后该差异缩到0.11%。1,800步显式阶段组还比同预算的新纯历史模型误差高 **2.45%**。先前合表曾把同名的 last-stage 和末帧持久性并为一列，已给持久性单独命名并重跑三组源表与设施回放，现在每个原始窗口、种子、模型和提前量严格一行。[900步绝对值与配对](domains.csv) · [1,800步](budget1800/domains.csv) · [固定最终组](additive/domains.csv) · [文件配对和动态指标](paired.csv)

粗网格方向诊断先扣掉合法的四种最终预测视图，再允许真实目标选择每窗口或每个局部块、提前量的正交系数。在16×32的面积平均误差下，实际阶段方向的单窗口上限平均 **1.10%**，等容量空间错位为 **0.70%**。局部真值上限分别是 **22.92% / 20.83%**。局部上限的自由度很高，且使用较粗、已平均的目标。说明部分对齐的阶段信息还有方向潜力，不能直接转述为可部署的整幅预测能力。[条件方向诊断](span_domains.csv) · [诊断协议](SPAN_PROTOCOL.md)

旧 MeshGraphNets 和 NTNU 各用已有8条原始轨迹的缓存复放。MeshGraphNets 阶段组物理 MSE 约8.02×10⁻⁴，低于本轮最终组8.92×10⁻⁴，但高于相同预算历史重训7.56×10⁻⁴和既有旧历史7.17×10⁻⁴。NTNU 阶段组约1.19×10⁻⁴，高于 FFORMA6 的7.51×10⁻⁵和经验组合约7.70×10⁻⁵；同权重换历史查询几乎不改变 NTNU 的阶段组分数。复放没有新增原生采样，也未打开预留的12条独立网格速度记录。[旧设施回放与指纹](development/receipt.json) · [逐文件绝对值](development/files.csv)

下一步的低成本校验对同一合法前缀延长验证时长。三种子从内部系数起点复核，12帧误差仍不能改善同架构的原始运动对照。[观测时长对照](HORIZON_RESULTS.md)

## 复现与真实推理

缓存与冷推理核对，含主干路径四次原生去噪，严格 X-only 路径零次。包括叠加最终中心，两类模型都只用同一次原始预测。七条核对路径的最大物理速度差不足2.0×10⁻⁵，独立 A100 单窗阶段路径约176 ms，X-only 约137 ms。改变真值张量不改变部署输入。只改较晚的查询张量时较早输出保持严格不变。最初的统一512倍 FP16 阶段分支在优化第2步出现下溢；真实源窗口测试确认提高缩放后梯度存在，五臂统一使用4,096倍缩放重跑，预测物理残差与损失都在 FP32。没有保留失败训练的分数。[独立推理核对](issue_audit.csv) · [确定性检查](input_checks.json) · [第一次训练失败回执](train_underflow_rejected.log)

```bash
source ../shadow_operator/env.sh
export PYTHONPATH="$PWD:$PWD/..:$PYTHONPATH" OPENBLAS_NUM_THREADS=1
python stage_data.py source_selection sim_validation valid fit sim_fit train
python train_stage.py
python train_stage.py --steps 1800
python stage_addition.py --prepare
python stage_addition.py
python score_stage.py
python score_stage.py --steps 1800 --output budget1800
python score_stage.py --additive
python stage_span.py
python replay_stage.py
python support_horizon.py
python support_horizon.py --interior --seeds 42 7 109
python audit_stage.py
python plot_stage.py
python plot_stage.py --report budget1800
python plot_stage.py --report additive
python issue_stage.py observed_20.npy forecast_20.npy
python issue_stage.py --additive observed_20.npy extra_forecast_20.npy
```

输入实体速度形状为 `[2,20,32,64]` 或 batch 格式。每条曲线都来自完整20帧物理结果。[实测20帧 MSE](figures/source_selection_source_stride1_mse.png) · [相对 Native](figures/source_selection_source_stride1_correction.png) · [逐帧完整数据](physical_leads.csv.gz)
