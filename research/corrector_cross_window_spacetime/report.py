"""Generate the Chinese decision report and the registered real-data figures."""

from collections import defaultdict
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from research.corrector_window_study.data import read_json

from .matrix import HISTORY_BRANCHES, PRESSURE
from .protocol import FIGURES, OUT


def read(name):
    with (OUT / (name + ".csv")).open(newline="") as rows:
        return list(csv.DictReader(rows))


def match(rows, **values):
    return [r for r in rows if all(r[k] == v for k, v in values.items())]


def signed(value):
    return f"{float(value):+.3g}"


def percentage(row):
    return f"{float(row['pct']):+.3f}% [{float(row['lower_pct']):+.3f}%, {float(row['upper_pct']):+.3f}%]"


def level(rows):
    if not rows:
        return "数据不足无法判断"
    if all(float(r["lower"]) > 0 for r in rows):
        return "支持"
    if any(float(r["gain"]) > 0 for r in rows):
        return "部分支持"
    return "未支持"


def comparison(rows):
    return "。".join(f"{r['arm']} 对 {r['control']} 为 {percentage(r)}" for r in rows)


def write_report(frozen):
    score = read("scores")
    physical = read("leads")
    contrasts = read("contrasts")
    test = match(contrasts, split="period_extended", policy="fixed")
    losses = match(read("loss_ablation"), split="period_extended", policy="fixed")
    cross = match(read("boundary_ablation"), split="period_extended", policy="fixed")
    effects = match(read("factorial_effects"), split="period_extended", policy="fixed")
    interaction = match(read("input_boundary_interactions"), split="period_extended", policy="fixed", lead="")[0]
    runtime = match(read("inference_cost"), phase="hot")
    truth = {r["field"]: float(r["rms"]) for r in match(read("boundary_statistics"), group="all", channel="all")}
    chosen = frozen["selections"]["extended"]
    candidate = chosen["arm"]
    ref_rows = match(test, endpoint="P10")
    b_rows = [r for r in contrasts if r["split"] in ("period_new", "period_extended", "historical_unique")
              and r["policy"] == "fixed" and r["arm"] == candidate and r["control"] == "B"]
    preferred = candidate if len(b_rows) == 3 and all(float(r["lower"]) > 0 for r in b_rows) else "B"
    armed = ("CR-R-F1111", "CR-R-J4-BV", "CR-R-J4-BA", "CR-R-J4-cross-add",
             "CR-RP-F1111", "CR-RP-J4-BV", "CR-RP-J4-BA", "CR-RP-J4-cross-add")
    group_leads = [r for r in match(physical, split="period_extended", policy="fixed") if r["arm"] in set(armed)]
    early = match(read("lead_contrasts"), split="period_extended", policy="fixed")
    within = {(r["arm"], r["lead"], r["endpoint"]): r for r in early}
    matching = match(read("boundary_matching"), split="period_extended", policy="fixed", cohort="all", channel="all")
    matching = {(r["arm"], r["structure"]): float(r["matching_mse"]) for r in matching}
    p8 = f"窗内历史收益 {signed(interaction['history_gain_in'])}，附加边界后 {signed(interaction['history_gain_cross'])}，" \
         f"交互 {signed(interaction['gain'])} [{signed(interaction['lower'])}, {signed(interaction['upper'])}]。单位为物理 MSE。"
    p1 = match(test, endpoint="P1")
    p3, p4, p5, p6 = [match(cross, endpoint=p) for p in ("P3", "P4", "P5", "P6")]
    p9 = match(test, endpoint="P9")
    history_rows = [r for r in test if r["endpoint"] in ("P8-history-in", "P8-history-cross")]
    pressure = [r for r in contrasts if r["split"].startswith("holdout_") and r["endpoint"] == "P5"]
    costs = frozen["training_count"]
    training_cost = read("training_cost")
    elapsed = sum(float(r["current_elapsed_seconds"]) for r in training_cost)/3600
    updates = sum(int(r["current_optimizer_updates"]) for r in training_cost)
    pressure_text = "。".join(f"Re {PRESSURE[r['split'].split('_')[-1]]} {r['arm']} {percentage(r)}" for r in pressure)

    def leads_for(endpoint, which):
        return [r for r in early if r["endpoint"] == endpoint and int(r["lead"]) in which]

    def lead_detail(rows):
        return "。".join(f"{r['arm']} 第 {r['lead']} 帧 {percentage(r)}" for r in rows)

    def boundary_change(branch, structure):
        before = matching[branch+"-F1111", structure]
        after = matching[branch+"-J4-cross-add", structure]
        return signed(after-before)

    singles_mag_dir = [r for r in losses if r["endpoint"] in ("single-magnitude", "single-direction")]
    singles_vel_acc = [r for r in losses if r["endpoint"] in ("single-velocity", "single-acceleration")]
    eps = [r for r in effects if r["order"] == "2"]
    choose_b = match(ref_rows, control="B")
    answer = [
        ("单阶段完整残差", level(choose_b), comparison(ref_rows)+f"。扩展开发选出 {candidate}，第 {chosen['step']} 步。"),
        ("真实历史输入", level(history_rows), comparison(history_rows)+"。历史输入干预单独报告。"),
        ("MAG 与 DIR", level(singles_mag_dir), comparison(singles_mag_dir)+"。"),
        ("VEL 与 ACC", level(singles_vel_acc), comparison(singles_vel_acc)+"。"),
        ("四项联合收益", level(p1), comparison(p1)+"。两因素物理 MSE 交互为 "+
            "。".join(f"{r['branch']} {r['effect']} {signed(r['gain'])}" for r in eps)+"。"),
        ("逐项移除", level([r for r in losses if r["endpoint"].startswith("P2-")]),
         comparison([r for r in losses if r["endpoint"].startswith("P2-")])+"。正值表示移除后的误差下降。"),
        ("窗口重启处真实残差不连续", "支持", f"跨窗一阶 RMS {truth['true_boundary_first']:.6g}，窗内 "+
         f"{truth['true_internal_first']:.6g}。两个跨窗二阶 RMS {truth['true_boundary_second_1']:.6g} 和 "+
         f"{truth['true_boundary_second_2']:.6g}，窗内 {truth['true_internal_second']:.6g}。"+
         f"真实流场边界 RMS {truth['observed_flow_boundary']:.6g}。"),
        ("跨窗口一阶与首帧", level(leads_for("P3", {1})), lead_detail(leads_for("P3", {1}))+"。"),
        ("跨窗口二阶与前两帧", level(leads_for("P4", {1, 2})), lead_detail(leads_for("P4", {1, 2}))+"。"),
        ("仅边界与完整时间约束", level(p6), comparison(p6)+"。完整均值与附加形式比较为 "+
         comparison(match(cross, endpoint="normalization"))+"。"),
        ("中后期预测权衡", level(leads_for("P5", range(3, 21))), comparison(p5)+"。"+
         f"第 3–20 帧共有 {sum(float(r['gain'])>0 for r in leads_for('P5',range(3,21)))}/"+
         f"{len(leads_for('P5',range(3,21)))} 个跨窗对照点估计改善。"),
        ("输入与训练边界条件交互", level([interaction]), p8),
        ("CR-RP 的历史参考成本", level(p9), comparison(p9)+"。"+
         "。".join(f"{r['model']} 热缓存 {float(r['median_ms']):.3f} ms" for r in runtime if r["model"] in ("CR-R", "CR-RP"))+"。"),
        ("真实结构匹配", "尚未执行", "同一历史锚点在一阶和首个二阶匹配中抵消。第二个二阶匹配约束当前两帧误差组合。"),
        ("显式残差传导", "尚未执行", "正式配置保留三层单头 CNN。未增加显式传导结构。"),
        ("对旧纠错体系的竞争力", level([r for r in ref_rows if r["control"] in ("B", "ID_TM2", "AE0_EN")]),
         comparison([r for r in ref_rows if r["control"] in ("B", "ID_TM2", "AE0_EN")])+"。两个压力队列 "+
         pressure_text+"。"),
        ("创新证据与研究假设", level(p5), comparison(p5)+"。区间来自 10,000 次轨迹配对重抽样。"+
         "同一批历史轨迹经过重复使用。库存核验没有找到真正独立的新轨迹。"),
        ("推荐", "支持" if preferred == candidate else "部分支持",
         f"默认运行建议 {preferred}。扩展开发研究候选为 {candidate}，具体共同 λ、掩码和归一化见冻结记录。"+
         "优先使用完整三个时间范围、工况和冷缓存成本复核。"),
    ]
    assert len(answer) == 18
    output = ["# DiPred 单阶段跨窗口残差传导与时空连续性", "",
              f"默认运行建议 **{preferred}**。研究候选 **{candidate}**。正式训练和复用统计为 `{costs}`。",
              f"本轮完成配置的优化器更新为 {updates:,} 步，训练累计耗时 {elapsed:.2f} 小时。技术恢复尝试单独登记。",
              f"主训练 822 窗、46 条轨迹。原开发 24 窗，主开发 492 窗。共同 λ 为 `{read_json(OUT/'common_weights.json')['weights']}`。", "",
              "## 固定 6000 步的完整主矩阵", "",
              "| 配置 | 扩展开发 MSE | 历史 24 窗 MSE | 额外 168 窗 MSE | 去重 264 窗 MSE |",
              "| --- | ---: | ---: | ---: | ---: |"]
    table = {(r["split"], r["arm"]): float(r["mse"]) for r in score if r["policy"] == "fixed"}
    for arm in sorted(frozen["selections"]["model_checkpoint"]):
        values = " | ".join(f"{table[s,arm]:.9g}" for s in ("development_extended", "historical_test", "period_extended", "historical_unique"))
        output.append(f"| {arm} | {values} |")
    output.extend(["", "## 额外 168 窗重点早期帧", "",
                   "| 配置 | 帧 | MSE | 相对 Native | 相对自身 MSE 基线 | C | U | G |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for row in group_leads:
        if int(row["lead"]) in (1, 2):
            own = within[row["arm"], row["lead"], "P7-all-own-MSE"]
            output.append(f"| {row['arm']} | {row['lead']} | {float(row['mse']):.8g} | {float(row['native_pct']):+.3f}% | "
                          f"{float(own['pct']):+.3f}% | "+" | ".join(signed(row[k]) for k in ("C", "U", "G"))+" |")
    output.extend(["", "跨窗附加损失相对 J4-in 的结构匹配 MSE 变化。负值表示误差下降。", "",
                   "| 分支 | 一阶边界 | 第一个二阶边界 | 第二个二阶边界 |",
                   "| --- | ---: | ---: | ---: |"])
    for branch in HISTORY_BRANCHES:
        shifts = " | ".join(boundary_change(branch, k) for k in ("boundary_first", "boundary_second_1", "boundary_second_2"))
        output.append(f"| {branch} | {shifts} |")
    output.extend(["", "## 历史输入干预", "",
                   "以正确历史为基准。正值表示改变历史后物理 MSE 升高。下表报告第 1、2 帧的等权平均。", "",
                   "| 队列 | 配置 | 同 Re 异轨 | 置零 | 时间反转 | 屏蔽末帧 | 屏蔽末两帧 |",
                   "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for scope in ("train", "development_extended", "period_extended"):
        variants = defaultdict(list)
        for row in read(f"history_interventions_{scope}"):
            if row["lead"] in ("1", "2"):
                variants[row["arm"], row["policy"]].append(float(row["correct_benefit"]))
        for arm in sorted({arm for arm, _ in variants}):
            changes = [variants.get((arm, policy)) for policy in ("donor", "zero", "reverse", "mask_last", "mask_last_two")]
            formatted = " | ".join(signed(mean(v)) if v else "无合规供体" for v in changes)
            output.append(f"| {scope} | {arm} | {formatted} |")
    output.extend(["", "## 历史时段和工况迁移", "",
                   f"扩展开发固定步候选 {candidate} 的整窗物理 MSE 降幅及配对区间。", "",
                   "| 历史队列 | 对 Native | 对 B | 对 AE0_EN |",
                   "| --- | ---: | ---: | ---: |"])
    for scope in ("historical_test", "period", "period_new", "period_extended", "historical_unique"):
        rows = match(contrasts, split=scope, policy="fixed", endpoint="P10", arm=candidate)
        values = {r["control"]: percentage(r) for r in rows}
        transfers = " | ".join(values.get(k, "—") for k in ("Native", "B", "AE0_EN"))
        output.append(f"| {scope} | {transfers} |")
    output.extend(["", "两种压力工况的窗内训练与额外跨窗监督比较。", "",
                   "| Re | 配置 | 对同分支 J4-in |",
                   "| ---: | --- | ---: |"])
    for row in pressure:
        re = PRESSURE[row["split"].split("_")[-1]]
        output.append(f"| {re} | {row['arm']} | {percentage(row)} |")
    for i, (question, strength, evidence) in enumerate(answer, 1):
        output.extend(["", f"## {i}. {question}", "", f"**{strength}。** {evidence}"])
    output.extend(["", "## 交付与复现", "",
                   "所有百分比以轨迹等权物理 MSE 聚合后计算。历史时段去重为 264 窗、12 条轨迹。压力工况只检验 Corrector，冻结主干曾接触相应轨迹。",
                   "错误历史供体从同 Re 的其他训练轨迹按时间索引匹配。无合规供体的队列仍保留置零、反转和末帧屏蔽，供体覆盖范围见对应清单。推理干预描述输入依赖。",
                   "", "[全 20 帧](leads.csv) · [逐帧配对](lead_contrasts.csv) · [因子效应](factorial_effects.csv) · "+
                   "[边界消融](boundary_ablation.csv) · [工况](holdout_results.csv) · [训练成本](training_cost.csv) · [运行成本](inference_cost.csv) · "+
                                    "[复现协议](PROTOCOL.md) · [图表](../../.User/corrector_cross_window_spacetime)", "",
                   "[训练历史干预](history_interventions_train.csv) · [开发历史干预](history_interventions_development_extended.csv) · "
                   "[较晚历史干预](history_interventions_period_extended.csv)", ""])
    (OUT / "DECISION_REPORT.md").write_text("\n".join(output), encoding="utf-8")


def draw_figures(frozen):
    FIGURES.mkdir(parents=True, exist_ok=True)
    figures = []

    def save(fig, number, label):
        path = FIGURES / f"{number:02d}_{label}.png"
        fig.tight_layout()
        fig.savefig(path, dpi=145, bbox_inches="tight")
        plt.close(fig)
        figures.append(path)

    def bars(ax, labels, values, title, y_label):
        points = np.arange(len(values))
        ax.bar(points, values, color=["#276792" if v >= 0 else "#b84036" for v in values])
        ax.set(xticks=points, ylabel=y_label, title=title)
        ax.set_xticklabels(labels, rotation=55, ha="right", fontsize=8)
        ax.axhline(0, color="#596370", linewidth=.6)

    fixed = match(read("scores"), policy="fixed")
    late = match(fixed, split="period_extended")
    candidate = frozen["selections"]["extended"]["arm"]
    named = ("CR0-J4-cross-add", "CR-R-F1111", "CR-R-J4-cross-add", "CR-RP-F1111", "CR-RP-J4-cross-add", candidate, "B")
    chosen = tuple(dict.fromkeys(named))
    focus = ("CR-R-F1111", "CR-R-J4-cross-add", "CR-RP-F1111", "CR-RP-J4-cross-add")
    base = {r["arm"]: float(r["mse"]) for r in late}
    results = match(read("factorial_scores"), split="period_extended", policy="fixed")
    fig, axes = plt.subplots(2, 1, figsize=(12, 7))
    for ax, branch in zip(axes, HISTORY_BRANCHES):
        cells = sorted((r for r in results if r["arm"].startswith(branch+"-F")), key=lambda r: r["arm"])
        bars(ax, [r["arm"].split("-F")[-1] for r in cells], [100*(1-float(r["mse"])/base[branch+"-F0000"]) for r in cells],
             branch+" full factorial (MAG, DIR, VEL, ACC)", "MSE gain vs own MSE (%)")
    save(fig, 1, "factorial")

    ablation = match(read("loss_ablation"), split="period_extended", policy="fixed")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, branch in zip(axes, HISTORY_BRANCHES):
        rows = [r for r in ablation if r["arm"].startswith(branch+"-") and r["endpoint"].startswith("P2-")]
        bars(ax, [r["endpoint"][3:] for r in rows], [float(r["pct"]) for r in rows], branch+" drop one term", "MSE gain vs J4-in (%)")
    save(fig, 2, "remove_each")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, branch in zip(axes, HISTORY_BRANCHES):
        var = ["F1100", "F1111", "S-BV", "S-BA", "S-BOTH", "J4-BV", "J4-BA", "J4-cross-add", "J4-cross-mean"]
        bars(ax, var, [100*(1-base[branch+"-"+name]/base[branch+"-F0000"]) for name in var],
             branch+" temporal comparison", "MSE gain vs own MSE (%)")
    save(fig, 3, "boundary_ablation")

    stat = {r["field"]: float(r["rms"]) for r in match(read("boundary_statistics"), group="all", channel="all")}
    fig, ax = plt.subplots(figsize=(9, 4.6))
    names = ["true_boundary_first", "true_internal_first", "previous_internal_first", "true_boundary_second_1",
             "true_boundary_second_2", "true_internal_second", "observed_flow_boundary", "native_flow_boundary"]
    bars(ax, [n.replace("_", " ") for n in names], [stat[n] for n in names], "Training residual and flow structure", "Physical RMS")
    save(fig, 4, "true_boundary_statistics")

    fig, ax = plt.subplots(figsize=(7, 4))
    names = ["previous_lead_19", "previous_lead_20", "current_lead_1", "current_lead_2"]
    bars(ax, [n.replace("_", " ") for n in names], [stat[n]**2 for n in names], "Residual energy across forecast reset", "Physical mean square")
    save(fig, 5, "forecast_reset")

    fields = defaultdict(lambda: np.zeros((32, 64)))
    for row in read("fixed_fields"):
        fields[row["field"], row["channel"]][int(row["iy"]), int(row["ix"])] = float(row["value"])
    names = ("past20", "truth1", "truth2", "CR-R-J4-cross-add-lead1")
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5))
    bounds = max(abs(fields[n, c]).max() for n in names for c in ("u", "v"))
    for cy, channel in enumerate(("u", "v")):
        for cx, name in enumerate(names):
            ax = axes[cy, cx]
            ax.imshow(fields[name, channel], cmap="coolwarm", vmin=-bounds, vmax=bounds)
            ax.set_title(channel+" "+name, fontsize=8)
            ax.set_axis_off()
    save(fig, 6, "fixed_case_fields")

    boundaries = match(read("boundary_matching"), split="period_extended", policy="fixed", cohort="all", channel="all")
    for num, structures in ((7, ("boundary_first",)), (8, ("boundary_second_1", "boundary_second_2"))):
        fig, axes = plt.subplots(1, len(structures), figsize=(7*len(structures), 4.5), squeeze=False)
        for ax, structure in zip(axes[0], structures):
            index = {r["arm"]: float(r["matching_mse"]) for r in match(boundaries, structure=structure)}
            bars(ax, chosen, [index[name] for name in chosen], structure.replace("_", " "), "Matching MSE")
        save(fig, num, "first_matching" if num == 7 else "second_matching")

    all_leads = match(read("leads"), split="period_extended", policy="fixed")
    fig, ax = plt.subplots(figsize=(11, 4.8))
    for arm in chosen:
        series = sorted(match(all_leads, arm=arm), key=lambda r: int(r["lead"]))
        ax.plot(range(1, 21), [float(r["native_pct"]) for r in series], ".-", label=arm)
    ax.set(xlabel="Lead", ylabel="MSE gain vs Native (%)", xticks=range(1, 21))
    ax.axhline(0, color="gray", lw=.7)
    ax.legend(fontsize=7)
    save(fig, 9, "twenty_leads")

    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for ax, term in zip(axes, ("C", "U", "G")):
        for arm in focus:
            series = sorted(match(all_leads, arm=arm), key=lambda r: int(r["lead"]))
            ax.plot(range(1, 21), [float(r[term]) for r in series], label=arm)
        ax.set(ylabel=term, xticks=range(1, 21))
    axes[0].legend(fontsize=7)
    axes[-1].set_xlabel("Lead")
    save(fig, 10, "lead_c_u_g")

    fig, ax = plt.subplots(figsize=(9, 4))
    interaction = [r for r in match(read("input_boundary_interactions"), split="period_extended", policy="fixed") if r["lead"]]
    ax.plot(range(1, 21), [float(r["history_gain_in"]) for r in interaction], label="J4-in history gain")
    ax.plot(range(1, 21), [float(r["history_gain_cross"]) for r in interaction], label="Cross-add history gain")
    ax.plot(range(1, 21), [float(r["gain"]) for r in interaction], label="Interaction")
    ax.set(xlabel="Lead", ylabel="Signed physical MSE gain", xticks=range(1, 21))
    ax.axhline(0, color="gray", lw=.7)
    ax.legend(fontsize=8)
    save(fig, 11, "history_boundary_interaction")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    pairs = match(read("factorial_effects"), split="period_extended", policy="fixed", order="2")
    for ax, branch in zip(axes, HISTORY_BRANCHES):
        panel = match(pairs, branch=branch)
        bars(ax, [r["effect"] for r in panel], [float(r["gain"]) for r in panel], branch, "Factorial MSE gain interaction")
    save(fig, 12, "spatial_temporal_interaction")

    fig, axes = plt.subplots(3, 1, figsize=(11, 9))
    for ax, table, key in zip(axes, ("trajectories", "regimes", "channels"), ("trajectory", "re", "channel")):
        panel = match(read(table), split="period_extended", policy="fixed", arm=candidate)
        bars(ax, [r[key] for r in panel], [float(r["native_pct"]) for r in panel], table, "MSE gain vs Native (%)")
    save(fig, 13, "trajectory_re_channel")

    fig, ax = plt.subplots(figsize=(11, 4.5))
    scopes = ("development_extended", "historical_test", "period", "period_new", "period_extended", "historical_unique",
              "holdout_upper", "holdout_lower")
    for arm in chosen:
        index = {r["split"]: float(r["native_pct"]) for r in match(fixed, arm=arm)}
        ax.plot(range(len(scopes)), [index.get(s, np.nan) for s in scopes], ".-", label=arm)
    ax.set(xticks=range(len(scopes)), ylabel="MSE gain vs Native (%)")
    ax.set_xticklabels(scopes, rotation=45, ha="right")
    ax.legend(fontsize=7)
    save(fig, 14, "time_and_regime_transfer")

    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    norms = read("gradient_diagnostics")
    mags = tuple(dict.fromkeys(r["term"] for r in norms))
    for col, branch in enumerate(HISTORY_BRANCHES):
        batch = match(norms, branch=branch)
        for ax, key, label in zip(axes[:, col], ("weighted_norm", "raw_loss"), ("Weighted gradient L2", "Raw loss")):
            bars(ax, mags, [mean(float(r[key]) for r in match(batch, term=t)) for t in mags], branch+" step 1000", label)
    save(fig, 15, "training_gradients")

    fig, ax = plt.subplots(figsize=(8, 4.6))
    aliases = {"CR-R": "CR-R-F0000", "CR-RP": "CR-RP-F0000", "primary": candidate}
    for r in match(read("inference_cost"), phase="hot"):
        arm = r["model"]
        score = base[aliases.get(arm, arm)]
        x = float(r["median_ms"])
        ax.scatter(x, score, s=38)
        ax.annotate(arm, (x, score), xytext=(3, 4), textcoords="offset points", fontsize=8)
    ax.set(xlabel="End-to-end median (ms)", ylabel="Physical MSE on the extra 168 windows")
    save(fig, 16, "accuracy_latency_complexity")
    assert len(figures) == 16
    return figures
