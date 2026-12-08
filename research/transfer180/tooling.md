# 接入记录

控制器使用仓库已有的独立检出与 Python 3.11。逐项阅读 README、SKILL、references/workflow.md、顶层及 init CLI 帮助，版本 `0089369`。使用前台 init / finish / status / history / report / archive，Git 提交、守卫与回退由控制器执行。额外的父节点、训练曝光和机制判读属于本项目。[固定 MIT 控制器](https://github.com/leo-lilinxiao/codex-autoresearch/tree/0089369d803a2f3fa2a804aaf854c194cbc00241)

参考 AIDE 的父子候选关系与 ShinkaEvolve 的档案组织，未接入第二个控制器。[AIDE，MIT](https://github.com/WecoAI/aideml/tree/b39bb0e145e7785bcbc29e1b5d123f01d8f04c2c) · [ShinkaEvolve，Apache-2.0](https://github.com/SakanaAI/ShinkaEvolve/tree/66206d65c5e3b647199532055c8ceb41c96683f8)

沿用固定评测、假设—试验—反思组织思想。固定 Karpathy 检出根目录无 LICENSE；Extend 未选定许可证。只阅读公开描述。[Karpathy](https://github.com/karpathy/autoresearch/tree/228791fb499afffb54b46200aca536f79142f117) · [Extend](https://github.com/jiaaijia/AutoResearch-Extend/tree/406c91c9257c4fb6e51356e8fb45c86b43a9d666)

Solver-in-the-Loop 提供展开训练思路；A 使用本项目冻结四次降噪图，B 以原生 autograd 对线性适配参数和解析更新求导，未引入新依赖。小参数状态显式传递，当前展开可直接放入显存。[Solver-in-the-Loop，MIT](https://github.com/tum-pbs/Solver-in-the-Loop/tree/f514fcf53c5c955677fb9cbe24c3a17606eef5eb) · [TorchOpt，Apache-2.0](https://github.com/metaopt/torchopt/tree/960fb0aa53f27bad1af0bdf018b5ad4be077949a) · [PyTorch functional_call](https://docs.pytorch.org/docs/stable/generated/torch.func.functional_call.html) · [激活检查点](https://docs.pytorch.org/docs/stable/checkpoint.html)
