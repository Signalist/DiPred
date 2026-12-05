# 可复核制品与运行修正

四份 *_predictions.pkl.gz 保留拟合时的原始浮点分数与文件身份，供 issue.py、report.py、continuous.py 直接复算。对应压缩CSV便于跨工具查阅。首次运行效用读出时，系统 sklearn 尝试通过 setuptools 扫描无读取权限的 h5py-3.11.0.dist-info，触发 PermissionError。随后使用该版本scikit-learn自带的无setuptools后备路径，四种对照全部计算完成。日志已在重试时由最终运行覆盖，此处记录首次异常的类型及原因。[合法输入和读出](../utility_crossfit/crossfit.py)

逆向逐窗核查最初要求不同批形的每个预测像素满足2×10⁻⁷的绝对容差。在数值尾迹上观察到最大5.85×10⁻⁷的超差。逐窗MSE的首轮阈值也未通过。随后固定了原始选模收执的矩阵乘法批形；系统环境强制TF32这一点可以在相同已发特征上单独复现。正式文件保存同批形和实际4窗部署两种误差以及端到端API的相对RMS。没有更改冻结权重。[数值复核](../reverse_review/REVIEW.md)

两设施的独立审查最初在读取成品网格表时把名为 dot 的数值列误作 pandas.DataFrame.dot 方法。改成列索引后重新完成全部核验。独立程序只读正式评分成品和身份摘要，受影响的临时结果未用于结论；原始正式分数没有变化。[独立聚合](review_facility.py)

仅删除本次在研究新目录中重定向产生的四个零字节日志，分别为 reverse_review/summary.log 和 utility_crossfit 的 continuous.log、issue.log、report.log。它们对应的实际输出表、权重、运行脚本及全部非空运行日志均保留。
