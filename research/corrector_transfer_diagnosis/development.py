"""Complete development-side diagnosis, candidate ranking and immutable freeze."""
from statistics import mean

import torch

from research.corrector.run import sha
from research.corrector_anchored_history.experiment import configuration
from research.corrector_anchored_history.references import materialize_norm
from research.corrector_anchored_history.stack import full_main
from research.corrector_incremental_factorial.core import prefix, stamp
from research.corrector_incremental_structure.fit import Fits
from research.corrector_residual_feedback.data import guard
from research.corrector_residual_optimization.fit import shared_plan
from research.corrector_simple_baseline.fit import table
from research.corrector_spacetime_validation.fit import atomic_json
from research.corrector_window_study.data import read_json

from .candidates import baseline_outputs, candidate_output, catalog
from .boundary import boundary_support
from .metrics import conditional_relations, means_with_optional, measures, observable_thresholds, observables
from .protocol import FOCAL, OUT
from .reference_analysis import reference_distribution, reference_matrix
from .references import development_views, mixed_training
from .selection import rank, score_development
from .time_data import add_times, expanded_development


def keyed_table(path,rows):
    columns = list(dict.fromkeys(key for r in rows for key in r))
    table(path,[{key:r.get(key) for key in columns} for r in rows])


def focal_diagnostics(study,views,models,basis):
    rows = []
    for split,view in views.items():
        baseline = baseline_outputs(view)
        output = {arm:(baseline[arm] if arm in baseline else candidate_output(study,view,models[arm],models[arm]["fixed"],basis))
                  for arm in FOCAL}
        for arm,estimate in output.items():
            rows.extend(measures(view,estimate,output["A0_EN"],basis,study.norm["std"],split,arm,"fixed",
                                 axes=("window","lead","channel","lead_channel")))
    aggregate = means_with_optional(rows,("split","arm","policy","axis","lead","channel"))
    table(OUT/"development_gain_diagnostics.csv",aggregate)
    return aggregate


def exploration(study,train,dev,basis,archive,diagnostics,contrasts):
    lead2 = {r["split"]:r for r in diagnostics if r["arm"]=="AE0_EN" and r["axis"]=="lead" and r["lead"]==2}
    repeat = all(lead2[s]["G_B"]<0 for s in ("train_oof","development","development_extended"))
    energy = repeat and all(lead2[s]["C_B"]>0 and lead2[s]["U_B"]>2*lead2[s]["C_B"]
                            for s in ("train_oof","development","development_extended"))
    switches = [r for r in contrasts if r["train_reference"] in ("ref0","ref1") and r["arm"]=="AE0"
                and r["switched_reference"]=="full"]
    consistent = all(r["G_B_lower"]>0 and r["G_H_lower"]>0 for r in switches)
    assert len(switches)==2
    summary = ["# 开发侧探索登记", "", "只使用训练、原开发与扩展开发证据。重点终点为第 2 帧净收益、完整 20 帧轨迹等权 MSE，以及历史头对同损失 A0 的增量。", ""]
    for split,row in lead2.items():
        summary.append(f"- {split} 的第 2 帧 G_B 为 {row['G_B']:+.8g}，C_B 为 {row['C_B']:+.8g}，U_B 为 {row['U_B']:.8g}。")
    for row in switches:
        summary.append(f"- {row['train_reference']} 切换至完整参考后，匹配减切换的 G_B 差为 {row['G_B_difference']:+.8g}，G_H 差为 {row['G_H_difference']:+.8g}。")
    summary.extend(["",f"- 跨训练与两个开发口径的第 2 帧负收益重复条件为 {repeat}。边界原因需要单独证据。",
                    f"- 两折相对 B 与 A0 均有一致匹配优先证据为 {consistent}。折权重重分配与训练轨迹比例同时变化，其诊断力有限。"])
    if energy:
        summary.extend(["", "登记一对强 EN 对照。共同 beta 加倍，权重从各自已归档第 1000 步接续。"
                              "唯一变动为 EN 权重。比较原 A0_EN、AE0_EN 和新配对。每头 6000 总步，预算 2 个完整项目。"
                              "完成本对照即停止训练扩展。"])
    else:
        summary.extend(["", "停止新增结构训练。方向 B 需要在训练和两个开发口径同时有正内积及过量能量的证据。"
                              "仅有历史第 2 帧现象时不能归因到 padding 或通过加重 EN 指定处理。"])
    text = "\n".join(summary)+"\n"
    log = OUT/"exploration_log.md"
    if log.is_file():
        assert log.read_text(encoding="utf-8")==text
    else:
        log.write_text(text,encoding="utf-8")
    models = {}
    if energy:
        schedule = shared_plan(train.data)
        engine = Fits(OUT,study.cache,train,dev,schedule,basis)
        for arm in ("A0","AE0"):
            warm = archive["models"][f"{arm}_MSE"]
            shared = prefix(warm,OUT)
            name = f"{arm}_EN_double"
            spec = stamp(engine.fit(name,configuration(arm,2*archive["beta"]),shared=shared),OUT)
            models[name] = dict(spec=spec,kind="anchored",fixed=6000,archived_early=spec["selected"]["step"],
                                eligible=True,steps=[r["step"] for r in spec["training"]])
    return models,dict(repeated_early_lead=repeat,energy_gate=energy,consistent_reference_gate=consistent)


def develop(study,train,dev,lineage,reference,archive,basis,new):
    if (OUT/"FROZEN.json").is_file():
        return guard(OUT)
    models,reuse = catalog(archive)
    original = development_views(study,dev,lineage,reference,archive,basis)
    switches = reference_matrix(study,original,new,archive,basis)
    reference_distribution(original,basis)
    add_times(study,dev)
    extended = expanded_development(study,dev)
    norm = materialize_norm(archive["normalization"],dev.p)
    expanded = full_main(study,extended,reference,basis,norm,archive["scale"],"development_extended")
    training = mixed_training(train,lineage,reference,archive,basis)
    rows = observables(training)
    limits = observable_thresholds(rows)
    atomic_json(OUT/"observable_thresholds.json",limits)
    table(OUT/"training_observables.csv",rows)
    table(OUT/"history_temporal_relations.csv",conditional_relations(training))
    diag = focal_diagnostics(study,{"train_oof":training,"development":original["full"],"development_extended":expanded},models,basis)
    boundary_support(original["full"],models,basis)
    optional,gates = exploration(study,training,original["full"],basis,archive,diag,switches)
    models.update(optional)
    table(OUT/"development_observables.csv",[dict(r,split=split) for split,view in
          (("development",original["full"]),("development_extended",expanded)) for r in observables(view)])
    rows = score_development(study,expanded,models,basis)
    selections = rank(rows,models,archive)
    assert len(new)==4 and len(optional)<=4
    atomic_json(OUT/"selections.json",selections)
    atomic_json(OUT/"candidate_reuse.json",reuse)
    atomic_json(OUT/"exploration_fits.json",optional)
    signed = set(read_json(OUT/"REGISTRATION.json")) | {"REGISTRATION.json","native_train.json","native_development.json",
              "reference_inputs_ref0.json","reference_inputs_ref1.json","reference_fits_ref0.json","reference_fits_ref1.json",
              "reference_fits.json","reference_switch_matrix.csv","reference_switch_trajectories.csv","reference_switch_contrasts.csv",
              "reference_distribution.csv","development_native.json","development_gain_diagnostics.csv","observable_thresholds.json",
              "development_checkpoint_windows.csv","development_selection_comparison.csv","development_leave_one_out.csv",
              "development_observables.csv","training_observables.csv","history_temporal_relations.csv","exploration_log.md",
              "selections.json","candidate_reuse.json","exploration_fits.json","boundary_support.csv"}
    signed.update(read_json(OUT/f"reference_inputs_ref{k}.json")["schedule"]["file"] for k in range(2))
    frozen = dict(prior_test_manifest_blob=archive["prior_test_manifest_blob"],basis_sha256=archive["basis_sha256"],
                  base=archive["backbone"],beta=archive["beta"],new_models=new,models=models,selections=selections,
                  exploration=gates,optional=sorted(optional),normalization=archive["normalization"],scale=archive["scale"],
                  development_identity=expanded.identity,development_references={k:v.identity for k,v in original.items()},
                  training_cost=dict(complete_new_heads=len(new)+len(optional),prefixes=len(new),reference_training=0),
                  bindings={file:sha(OUT/file) for file in sorted(signed)})
    atomic_json(OUT/"FROZEN.json",frozen)
    print("FROZEN",sha(OUT/"FROZEN.json"),selections["old"]["arm"],selections["extended"]["arm"],selections["early"]["arm"],flush=True)
    return frozen
