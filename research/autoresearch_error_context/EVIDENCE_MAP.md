# 接续研究证据

四个历史分支以 SOURCES.lock.json 中的远端分支头为准。三个指定提交与本次查询所得的分支头相同。v5 包含后续 utility_scope 多轮研究。以下是对实验选择有约束的历史证据，物理分数由相应文件提供，本轮表格另行生成。

|机制问题|已核对的证据|竞争解释或反例|本轮区分办法|
|---|---|---|---|
|区域相关|588b2c0 的 regional_transfer/results/paired.csv.gz 按 split、channel、query 配对比较 M3_joint、M3_separable 与 M3_independent。六区域均值对独立模型的主效应远大于新增双因子的效果。residual_joint_law/native_windows.csv.gz 包含不同成员数的原生评分。|单个区域尾部的下漏不能从平均 CRPS 推出。regional_transfer/RESULTS.md 与 results/files.csv.gz 显示低 Re 的 u 系统中心偏高。|锁定均值、尺度，各自更换依赖。对相同成员单列最大值和下尾。|
|有用的生成位置|3e02c4b 的 residual_campaign/transfer_point_pairs.csv 与 transfer_pairs.csv 保留同预算 flow 与直接头的逐域对比。受控圆柱与普通圆柱的迁移方向相反。|位置与生成训练目标可分离，单指标变好不能识别随机结构。|保留相关 flow 的反向噪声点估计和 BIV，概率比较单独使用 iid 成员。|
|观测内误差与简易组合|f5707e4 的 transferable_residuals/reference/history_adapt/used_files.csv.gz 与 paired_content_unique_strata.csv。翼型和 FSI 上回测重训相对屏蔽有价值，原源域不稳定。预警且末帧更准时逆误差加权仍能胜过神经组合。|误差权重可反映局部活动度或域身份，历史分支单独就能预测。历史模型 history.py 的 forward 只有 x。|强对强短前缀切点评估；用匹配活动输入、独立纯历史拟合、两种真实采样速度反驳。|
|主干的独立贡献|6becf9f 的 neural_error_context/replication_seed_matching.csv 按相同种子与 xonly 重训比较。数值普通圆柱与数值 FSI 受益，实测翼型与实测 FSI 反向。utility_scope/fixed_history、fixed_center 以及 fixed_operating 的强仿射/岭参照进一步压缩了创新空间。|全局较小的成对均值不能排除工况效应。已有 within_file_utility、native_joint_reliability、projected_hindcast_phase 做过代理预测器和真值诊断。|改为测量完整冻结端点自身在两个截点上的相对误差，匹配所有端点信息和原始观测；单独计入额外主干成本。|
|身份、数据与概率|f5707e4 的 field_content_matches.csv 有跨名称重复的连续场。v5 的 utility_scope/cohorts/v5_history_files.csv 更正了旧评分和拟合使用史。replication_probability.csv 与逐提前量点表分开。|同名参数的模拟与实测没有逐时配对；新头留出与全系统未见范围不同。|保留原登记与内容排重敏感性、分域报告、完整轨迹区间。外层 Re 只针对本轮系数；新增候选文件仍属于邻近项目训练池。|

复核入口为 `git show <来源提交>:research/<表路径>`。原方法的正面与失败结果都保留在这些提交中。
