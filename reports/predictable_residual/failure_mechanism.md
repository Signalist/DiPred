# SimpleRes 失效机制

用全场物理速度定义 (R=X-B) 和 (C=X_{\mathrm{corrected}}-B)。在同一窗内对网格、速度分量和 Lead 求均值，有

[
 \Delta\mathrm{MSE}=\langle R,R\rangle-\langle R-C,R-C\rangle=2A-Q,\quad
 A=\langle R,C\rangle,\quad Q=\langle C,C\rangle .
]

同时报告 (ho=A/\sqrt{\langle R,R\rangle Q})。Native 的修正场为零，表中将没有定义的对齐记作 0。原 SimpleRes 首要失效机制是低方向对齐配上过大的能量。对尚有弱正投影的 C 乘 (alpha)，对齐收益按 (alpha) 衰减，代价按 (alpha^2) 衰减，因此统一缩放很容易收回相对原 C0 的恶化。剩余误差由事后全局系数所能解释的 (A^2/Q) 限制。

应分别看正 (A) 但 (Q>2A)、负 (A)、和 (Q\simeq0) 三种情形。第一种可能通过缩幅转正，第二种需要方向改变或抑制，第三种接近 Native。分析中按轨迹、实测 Reynolds/攻角、Lead、变量、固定分区、外环、中心和主干梯度高值区汇总。等能量 FFT 给出三个物理波数频带的空间均值贡献。有限视窗允许频谱泄漏，对不同频带的解释限于相同测量窗口和处理口径。

小幅位移的离线对照将 C 沿单坐标移动 ±1 至 ±2 网格，只在共同内部域比较，报告对齐提升的事后上限。该上限约束已见到的修正场在少量全域平移下可能回收的方向误差。相位 Oracle 对 B 的导数估计是另一项独立诊断。两项都使用未来真值，评分和部署分别调用。

- [全轴归因](statistics/attribution.csv.gz)
- [分工况数据](statistics/conditions.csv)
- [方向、负方向能量及有限移位](statistics/direction.csv)
- [逐 Lead 图](figures/failure_mechanism.pdf)
