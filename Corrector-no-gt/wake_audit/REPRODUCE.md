# 尾流实验复现

从 `Corrector-no-gt` 目录运行。已有评分表时，以下命令可以校验冻结权重、核对逐工况统计并重新生成实验记录。

```sh
source env.sh
python -m wake_audit.lock verify
python -m wake_audit.verify_release
python -m wake_audit.report
```

## 从原始速度场重跑

源数据使用 RealPDEBench 的固定版本。准备工具核对 Arrow 分片和降采样数组的 SHA-256。已有原始分片时，可用 `--shards` 指定本地数据根目录；默认路径是 `shards/`。外部水槽数据按两组登记清单获取，并核对发布者 MD5。

```sh
source env.sh
python -m wake_audit.prepare_source forced_fit forced_dev forced_test
python -m complement.facility_data .cache/complement/independent-viv
python -m wake_audit.acquire .cache/wake-audit/sealed
python -m wake_audit.evaluate forced_dev
python -m wake_audit.evaluate forced_test
python -m wake_audit.evaluate historical --folder .cache/complement/independent-viv
python -m wake_audit.evaluate sealed --folder .cache/wake-audit/sealed
python -m wake_audit.tank_clock evaluate .cache/wake-audit/sealed
python -m wake_audit.analysis --sealed
python -m wake_audit.verify_release
python -m wake_audit.report
```

12 个登记工况的独立复跑对齐了 2,100 行预测评分和 864 行时钟对照。按工况聚合后，3,744 行配对比较也在相对容差 1e-6、绝对容差 2e-10 内一致。训练、选模和历史使用情况见[数据账本](HISTORY.md)，检验条件见[实验登记](REGISTRATION.md)。

RealPDEBench 数据使用 CC BY-NC 4.0 许可，法国水槽数据使用 Etalab Open Licence 2.0。使用数据时保留原作者署名及相应许可。仓库中的 Fourier 算子附带上游 Apache 2.0 许可和来源说明。[RealPDEBench 数据](https://huggingface.co/datasets/AI4Science-WestlakeU/RealPDEBench/tree/0ae4426085d250787f96d5456bc0d30ce5f277d2) · [水槽数据](https://doi.org/10.57745/HPA87O)
