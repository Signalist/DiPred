# 观测内位移状态未改善提前量相位读出

把三个合法短回测的真实误差投影到各自辅助预报的八个空间位移坐标，编码出发报初态。四种神经头读取相同的局部可识别度、观测运动、发报即时特征和冻结空间基。只有初始化的位移证据不同，分别来自真实有符号误差、同一误差的空间错位、误差幅值和零位移。辅助回测使用当前 20 帧里的真实后缀。未来状态由模型展开二十次，训练采用实际未来速度物理 MSE。 [预登记](STATE_PROTOCOL.md)

## 实际预报

主评价固定 180 步。下表以原件等权汇总三个种子的全 20 帧物理 MSE，正值表示降低误差。

| 有符号位移状态的对照 | 原实测面板 | 扩展实测面板 | 旧 Poitiers |
| --- | ---: | ---: | ---: |
| 源组两段校准岭 | +0.480% | +0.056% | +0.519% |
| 提前量相位读出 | −0.221% | −0.156% | −0.114% |
| 同容量无位移状态 | +0.0008% | −0.0019% | −0.0023% |

对无位移头的三个原件组区间均跨零，错位和无符号重训也未形成有符号状态的优势。在旧 Poitiers，相对校准岭的区间为 [−1.09%, 2.13%]，相对旧场地强岭为 +1.74% [−7.41%, 15.04%]。三个检查点均未超过提前量相位读出的三面板点估计。延长到 360 步后，扩展面板和旧 Poitiers 相对提前量读出分别多错 0.59% 和 0.51%。 [原件配对与各预算](state/comparison/poitiers/paired.csv) · [原面板](state/comparison/measured_original/paired.csv) · [扩展面板](state/comparison/measured_expanded/paired.csv)

原实测面板及旧 Poitiers 相对提前量相位读出的首帧误差分别多 1.14% 和 1.66%，对应原件组区间均不跨零。源扩展面板的末五帧多错 0.23%。原实测面板去窗均动态与 lag1/lag4 也退化。初始修正严格为零，第二步即有非零观察编码器梯度，训练阶段核验了完整点场 MSE 与八方向约简损失一致。实际首帧退化意味着单用晚期状态累积无法解释结果。 [训练原始日志](state/42/0/signed_state/train.csv) · [实际逐帧 MSE](state/figures/poitiers_rate2_mse.png) · [相对 Native 的逐帧修正率](state/figures/poitiers_rate2_correction.png)

## 有符号初态在后续帧的实际影响

固定每个已训练头的权重，仅将合法观测推得的位移初态替换为零位移，保留局部可识别度和所有即时发报输入。输出变化的 RMS 占学习增量 RMS 的比例，在三个面板从首帧的 4.21%、4.67%、5.74% 降到末帧的 0.13%、0.06%、0.06%。Poitiers 的绝对改变从 0.000118 m/s 降到约 0.000002 m/s。将观测误差空间错位得到相近的衰减。该干预未读取旧 Poitiers 的未来标签。配合重训结果，当前系统的限制一部分来自有符号初态的影响在早期已经较弱，并随预报推进迅速减小。仍需要检验直接让后续读出访问同一位移状态，能否改善实际预测。 [同一权重逐帧干预](state/support_effect/lead_effects.csv) · [完整逐窗干预](state/support_effect/effects.csv.gz)

## 样本与预算

三种子四折四臂，48 个 7,108 参数的模型，共 17,280 次优化更新，保留 144 个检查点。来源窗口的岭误差中心由同折以外的源 Reynolds 组拟合。原实测、扩展面板和旧 Poitiers 均使用既已登记的开发窗口，旧设施标签在新增预测锁定后读取。新增主干去噪为零，独立确认继续封存。汇总脚本修复了与列名重名的 DataFrame 方法，未重训模型。 [跨设施点锁定](state/poitiers/receipt.json) · [检查点核验](state_verification.json)

    source ../mixed_piv_state/measured_archive_env.sh
    source env.sh
    python train_phase_state.py issue
    python train_phase_state.py poitiers
    python score_phase_state.py
    python support_effect.py
    python verify_phase_state.py
