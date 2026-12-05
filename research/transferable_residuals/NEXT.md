# 复核与复现

本次交付状态为 `CANDIDATE_READY_FOR_REVIEW`。复核命题为观测窗内的实测误差状态能否预测下一段时空误差，以及在哪些可在发出预测前判断的条件下该状态优于相同容量的屏蔽对照。通用主干残差递推器尚未建立。[结论和适用范围](RESULTS.md)

从本研究目录开始，使用仓库配置的研究环境与授权私有流场挂载。Git 保存了实际权重、标识、登记、日志和逐文件指标。历史缓存路径由研究环境设置，重建第五批可设置 `PIV_ARCHIVE` 与 `DIPRED_NEW_PANEL_CACHE`。旧回执中的 PyTorch 文件容器哈希用于识别本次运行的具体文件，重新序列化应另外核对物理张量哈希。

~~~bash
source setup.sh
python issue_prefix.py observed.npy forecast.npy --arm history --seed 42
python issue_prefix.py observed.npy forecast_using_backbone.npy --arm global --seed 42
python verify_prefix.py
~~~

输入为物理速度数组，维度为 [2,20,32,64] 或 [batch,2,20,32,64]。上述两个入口都记录同一 DiPred 推理协议。仅调用历史预测网络时可用 `python reference/history_adapt/infer.py observed.npy history.npy --arm learned_risk --seed 42`。确实利用主干的空间方向预测可通过 `--arm ortho` 调用。

重评分已登记的两个关键批次时，在原工作区使用以下命令。仅当本地缺少对应速度缓存时，在循环中评分前运行 `python external_data.py "$phase"`。原权重、登记文件与缓存的身份在读取时核验。

~~~bash
source setup.sh
for phase in settings paired; do
    python score_settings.py "$phase"
    python direction_panel.py "$phase" --distribution
    python issue_risk_panel.py "$phase"
    python score_locked_panel.py "$phase"
    python radius.py "$phase"
    python prefix_regime.py "$phase"
    python matched_simple.py "$phase"
    python panel_review.py "$phase"
    python mechanism_curves.py "$phase"
done
python field_lineage.py
python seed_and_tail.py
python mechanism_curves.py settings --unique
python mechanism_curves.py paired --unique
python validate_release.py
~~~

源训练主读出及屏蔽对照可从 `reference/history_adapt` 运行 `python train.py --help` 和 `python readout_parts.py`，准确命令与参数见该目录的 RESULTS 和训练日志。其他已冻结反例的训练入口为 `python direction_coordinates.py`、`python reference_abstention.py`、`python issue_risk.py`。重新训练请使用独立 checkout。三种子空间坐标的屏蔽风险对照以 `direction_no_risk_refit.log` 和对应最终权重为准；早先的日志记录了修正屏蔽输入前的试验。数值不变性检查在 `prefix_issue_check.json`。
