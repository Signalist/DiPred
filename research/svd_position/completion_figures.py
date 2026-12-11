"""Render Fig. 1–11 from committed float32 arrays and raw CSV logs."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.colors as colors
import matplotlib.pyplot as plt
import numpy as np

from .completion_data import CHANNELS, FIELDS, PLAN, ROOT, Data, scan_groups, table
from .plot_data import LEADS, POSITIONS

FIELD_NAMES = dict(dipred="DiPred", res="Res", corrector="Corrector", pred_final="DiPred+C",
                   error_after="Error After", truth="Truth")
FORMAL = PLAN["matched_control"]
SCREEN = "screen.42.B.rho.0"


def run_label(data, name, historical_lambda=False):
    if name == "SimpleRes":
        return "λ=0 | historical SimpleRes" if historical_lambda else "Historical SimpleRes"
    if name in (FORMAL, SCREEN):
        return "Matched λ=0"
    info = data.runs[name]
    rho = info["rho_target"]
    label = f"λ={info['lambda_value']:.5g}" + (f" | ρ={rho:g}" if rho is not None else "")
    return label + (" | projected" if info.get("mode") == "projected" else "")


def save(fig, out, formats):
    out.parent.mkdir(parents=True, exist_ok=True)
    for suffix in formats:
        fig.savefig(out.parent / (out.name + "." + suffix), dpi=115, bbox_inches="tight")
    plt.close(fig)


def panels(data, case, channel, rows, title, out, formats):
    shared = data.shared(case)
    component = CHANNELS.index(channel)
    context = data.prior["cases"][case]
    scale = data.manifest["color_abs_max"][case]
    velocity = {"dipred", "pred_final", "truth"}
    used = {"velocity" if quantity in velocity else "residual" for _, quantity, _ in rows}
    norm = {kind: colors.TwoSlopeNorm(vcenter=0., vmin=-scale[kind][component], vmax=scale[kind][component])
            for kind in used}
    fig, axes = plt.subplots(len(rows), len(LEADS), figsize=(13.5, 1.55*len(rows) + 1.3),
                             sharex=True, sharey=True, squeeze=False)
    fig.subplots_adjust(left=.17, right=.85, bottom=.08, top=.90, wspace=.04, hspace=.07)
    field_cache = {}
    for y, (name, quantity, label) in enumerate(rows):
        if name not in field_cache:
            field_cache[name] = data.fields(case, name, shared)
        a = field_cache[name][quantity][component]
        kind = "velocity" if quantity in velocity else "residual"
        for x, lead in enumerate(LEADS):
            ax = axes[y, x]
            ax.pcolormesh(shared["x"], shared["y"], a[lead-1], shading="nearest",
                          cmap="RdBu_r", norm=norm[kind], rasterized=True, antialiased=False)
            ax.set_aspect("equal")
            ax.tick_params(labelsize=6, length=2)
            if y == 0:
                ax.set_title(f"Lead {lead}", fontsize=10)
            if y == len(rows)-1:
                ax.set_xlabel("x", labelpad=1)
        axes[y, 0].set_ylabel("y", labelpad=1)
        bounds = axes[y, 0].get_position()
        fig.text(.015, bounds.y0+bounds.height/2, label.replace(" | ", "\n"),
                 ha="left", va="center", fontsize=8)
    for idx, kind in enumerate(sorted(used)):
        ax = fig.add_axes([.89, .15+idx*.34, .014, .25])
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=norm[kind], cmap="RdBu_r"),
                           cax=ax, ticks=[norm[kind].vmin, 0., norm[kind].vmax])
        bar.ax.tick_params(labelsize=8)
        bar.set_label(f"{kind.capitalize()} ({channel})", fontsize=9)
    fig.suptitle(f"{title}\n{case}  ·  {context['trajectory_id']}  ·  origin {context['window_start']}  ·  {channel}",
                 y=.985, fontsize=13)
    save(fig, out, formats)


def fields_figures(data, out, formats, cases, include_screen, selected, compact):
    for case in cases:
        for channel in CHANNELS:
            for letter in POSITIONS:
                if compact and (case, channel) != ("typical", "u"):
                    continue
                name = data.manifest["representatives"][letter]
                spec = data.runs[name]
                objective = spec["objective"]
                if 1 in selected:
                    steps = [(name, f, FIELD_NAMES[f]) for f in FIELDS]
                    panels(data, case, channel, steps,
                           f"Fig. 1 | {letter} {objective} | {run_label(data, name)} | formal 600",
                           out / f"fig1/formal/{case}.{channel}.{letter}", formats)
                scan = data.manifest["formal_scan"][letter]
                for number, field in ((2,"corrector"), (3,"pred_final"), (4,"error_after")):
                    if number not in selected:
                        continue
                    rows = [("SimpleRes", field, run_label(data, "SimpleRes", True))]
                    rows.extend((n, field, run_label(data, n)) for n in scan)
                    rows.extend((scan[0], f, FIELD_NAMES[f]) for f in ("res", "truth"))
                    title = f"Fig. {number} | {letter} {objective} | {FIELD_NAMES[field]} | formal 600 | seed 42"
                    panels(data, case, channel, rows, title,
                           out / f"fig{number}/formal/{case}.{channel}.{letter}", formats)
            if 1 in selected and (not compact or (case, channel) == ("typical", "u")):
                name = "SimpleRes"
                panels(data, case, channel, [(name,f,FIELD_NAMES[f]) for f in FIELDS],
                       "Fig. 1 | Historical SimpleRes", out / f"fig1/historical/{case}.{channel}.SimpleRes", formats)
            if 5 in selected and (not compact or (case, channel) == ("typical", "u")):
                for kind, label in (("representatives","Original three-seed validation selection"),
                                    ("best_validation_seed42","Best validation, seed 42"),
                                    ("matched_rho","Common target ρ=0.12")):
                    adjusted = [(n,"pred_final",f"{p} {data.runs[n]['objective']} | {run_label(data,n)}")
                                for p,n in data.manifest[kind].items()]
                    rows = [(FORMAL,"dipred","DiPred"), *adjusted, (FORMAL,"truth","Truth")]
                    panels(data, case, channel, rows, f"Fig. 5 | {label} | formal 600 | seed 42",
                           out / f"fig5/formal/{case}.{channel}.{kind}", formats)
            if include_screen and (not compact or (case,channel) == ("typical","u")):
                for (letter, objective, phase, mode, seed), names in scan_groups(data.prior).items():
                    if compact and objective != PLAN["positions"][letter]["objective"]:
                        continue
                    for number, field in ((2,"corrector"), (3,"pred_final"), (4,"error_after")):
                        if number not in selected:
                            continue
                        ids = [SCREEN, *names] if mode == "rho" else names
                        rows = [("SimpleRes", field, run_label(data,"SimpleRes", True)),
                                *((n,field,run_label(data,n)) for n in ids),
                                (names[0],"res","Res"), (names[0],"truth","Truth")]
                        phase_label = f"{phase} {data.runs[names[0]]['update_count']}"
                        title = f"Fig. {number} | {letter} {objective} | {phase_label} | {mode} | seed {seed}"
                        out_name = f"fig{number}/{phase}/{case}.{channel}.{letter}.{objective}.{mode}.{seed}"
                        panels(data, case, channel, rows, title, out / out_name, formats)


def trace_plot(data, groups, columns, title, out, formats, annotate_raw=False, traces=None):
    fig, axes = plt.subplots(len(groups), len(columns), squeeze=False,
                             figsize=(3.65*len(columns), 2.25*len(groups)), layout=None)
    for j, (label, names) in enumerate(groups):
        for k, (column, desc) in enumerate(columns):
            ax = axes[j,k]
            for idx, name in enumerate(names):
                points = data.trace(name) if traces is None else traces[name]
                vals = [float(r[column]) if r.get(column) else np.nan for r in points]
                steps = [300 + int(r["step"]) for r in points]
                ax.plot(steps, vals, lw=1.1, color=f"C{idx}", label=run_label(data,name))
            ax.set_title(desc if j == 0 else "", fontsize=9)
            if k == 0:
                ax.set_ylabel(label)
            if j == len(groups)-1:
                ax.set_xlabel("Global update")
            ax.grid(alpha=.2)
            if k == len(columns)-1:
                ax.legend(fontsize=6, loc="best")
            if annotate_raw and column == "svd_loss" and names[0] in (FORMAL, SCREEN):
                ax.text(.03, .95, "λ=0: SVD inactive", va="top", transform=ax.transAxes, fontsize=6)
    fig.suptitle(title)
    fig.tight_layout(rect=[0,0,1,.96])
    save(fig,out,formats)


def traces(data, out, formats, selected, screen):
    full = [(f"{k} | {PLAN['positions'][k]['objective']}", v)
            for k,v in data.manifest["formal_scan"].items()]
    loss = [("training_mse","Training MSE"), ("validation_mse_pre_update","Validation MSE"),
            ("svd_loss","Raw SVD Loss"), ("total_loss","Total Loss")]
    if 6 in selected:
        trace_plot(data, full, loss, "Fig. 6 | Formal 600 | seed 42 | constraint begins at global update 301",
                   out/"fig6/formal/training_loss", formats, True)
        components = table(data.root / "training/formal_component_mse.csv.gz")
        for channel in CHANNELS:
            channel_trace = {}
            for row in components:
                if row["channel"] == channel:
                    channel_trace.setdefault(row["id"], []).append(row)
            columns = [("train_mse",f"Training MSE ({channel})"),
                       ("validation_mse",f"Validation MSE ({channel})"),
                       ("raw_svd_loss_joint","Raw SVD Loss (joint)"),
                       ("total_loss_joint","Total Loss (joint)")]
            trace_plot(data, full, columns, f"Fig. 6 | Matched protocol repetition | 600 updates | seed 42 | component {channel}",
                       out/f"fig6/formal/training_loss_{channel}", formats, traces=channel_trace)
        if screen:
            for (letter, objective, phase, mode, seed), names in scan_groups(data.prior).items():
                names = [SCREEN, *names] if mode == "rho" else names
                trace_plot(data, [(f"{letter} | {objective}", names)], loss,
                           f"Fig. 6 | {phase} | {mode} | seed {seed}",
                           out/f"fig6/{phase}/{letter}.{objective}.{mode}.{seed}", formats, True)
    if 7 in selected:
        columns = [("mse_grad_norm","MSE gradient"), ("svd_grad_norm","Raw SVD gradient"),
                   ("weighted_svd_grad_norm","Weighted SVD gradient"), ("actual_ratio","Actual gradient ratio"),
                   ("cosine","Gradient cosine")]
        trace_plot(data, full, columns, "Fig. 7 | Formal gradient diagnostics | seed 42",
                   out/"diagnostics/fig7/formal/gradients", formats)
        projected = "full.42.P1-tail.projected.0.01"
        regular = "full.42.P1-tail.rho.0.01"
        layer_cols = sorted(k for k in data.trace(regular)[0] if k.endswith("/cosine"))
        trace_plot(data, [("A | P1-tail", [regular,projected])],
                   [(col,col.rsplit("/",1)[0]) for col in layer_cols],
                   "Fig. 7 | P1-tail reference and projected gradient cosines",
                   out/"diagnostics/fig7/formal/layer_cosines", formats)


def series(data, out, formats, selected):
    score_rows = table(data.root / "formal/test_by_lead_channel.csv")
    ci_rows = table(data.root / "formal/paired_by_lead_channel.csv")
    for channel in CHANNELS:
        for number in (8,9):
            if number not in selected:
                continue
            fig, axes = plt.subplots(4, 2, figsize=(12,10), squeeze=False,
                                     gridspec_kw={"width_ratios": [5,2]} if number == 9 else {})
            for j, (letter, names) in enumerate(data.manifest["formal_scan"].items()):
                for k, name in enumerate(names):
                    sel = [r for r in score_rows if r["method"]==name and r["channel"]==channel]
                    if number == 8:
                        for ax, key in zip(axes[j], ("mse","mse_calibrated")):
                            ax.plot([int(r["lead"]) for r in sel], [float(r[key]) for r in sel],
                                    color=f"C{k}", label=run_label(data,name))
                    else:
                        for ax, baseline in zip(axes[j], (FORMAL,"SimpleRes")):
                            subset = [r for r in ci_rows if r["method"]==name and r["channel"]==channel and r["baseline"]==baseline]
                            leads = [int(r["lead"]) for r in subset]
                            ax.plot(leads,[float(r["gain_pct"]) for r in subset],color=f"C{k}",label=run_label(data,name))
                            ax.fill_between(leads,[float(r["ci_low"]) for r in subset],
                                            [float(r["ci_high"]) for r in subset],color=f"C{k}",alpha=.10)
                for i,ax in enumerate(axes[j]):
                    if j == 0:
                        ax.set_title((("Physical MSE","Amplitude-calibrated MSE") if number == 8
                                      else ("Gain vs matched λ=0","Gain vs historical SimpleRes"))[i])
                    ax.set_xlim(1,20)
                    ax.set_xticks([1,4,8,12,16,20])
                    ax.grid(alpha=.2)
                axes[j,0].set_ylabel(f"{letter} | " + ("MSE" if number==8 else "Gain %"))
                axes[j,1].legend(fontsize=6,loc="best")
            fig.suptitle(f"Fig. {number} | Historical test trajectories | formal 600 | seed 42 | {channel}")
            fig.tight_layout(rect=[0,0,1,.96])
            save(fig,out/f"diagnostics/fig{number}/formal/{channel}",formats)


def heatmap(matrix, group_labels, levels, title, xlabel, bar, out, formats):
    fig, ax = plt.subplots(figsize=(max(7,len(levels)*1.2),1.5+.45*len(group_labels)))
    bounds = max(np.nanmax(np.abs(matrix)), 1e-9)
    image = ax.imshow(matrix,aspect="auto",interpolation="none",cmap="RdBu_r",vmin=-bounds,vmax=bounds)
    ax.set_xticks(range(len(levels)))
    ax.set_yticks(range(len(group_labels)))
    ax.set_xticklabels([f"{level:g}" for level in levels])
    ax.set_yticklabels(group_labels)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    fig.colorbar(image,ax=ax,label=bar)
    for j,k in zip(*np.where(np.isfinite(matrix))):
        ax.text(k,j,f"{matrix[j,k]:+.2f}",ha="center",va="center",fontsize=7)
    save(fig,out,formats)


def maps(data, out, formats, selected):
    if 10 in selected:
        rows = table(data.root.parent / "statistics/screen_grid.csv")
        for (phase,mode) in sorted({(r["phase"],r["mode"]) for r in rows if r["status"]=="ok"}):
            subset = [r for r in rows if r["phase"]==phase and r["mode"]==mode and r["status"]=="ok"
                      and 1<=int(r["position"])<=4 and r["same_step_gain_pct"]]
            if not subset:
                continue
            key = "lambda_value" if mode=="fixed" else "rho"
            levels = sorted({float(r[key]) for r in subset})
            groups = sorted({(r["position"],r["arm"]) for r in subset})
            matrix = np.full((len(groups),len(levels)),np.nan)
            for r in subset:
                matrix[groups.index((r["position"],r["arm"])),levels.index(float(r[key]))]=float(r["same_step_gain_pct"])
            heatmap(matrix,[f"{chr(64+int(p))} | {a}" for p,a in groups],levels,
                    f"Fig. 10 | {phase} | Validation screening | seed 42", "λ" if mode=="fixed" else "Target ρ",
                    "Validation gain (%)",out/f"diagnostics/fig10/{phase}/{mode}",formats)
    if 11 in selected:
        rows = table(data.root / "formal/test_by_lead_channel.csv")
        for ch in CHANNELS:
            levels = sorted({r for pos in PLAN["positions"].values() for r in pos["rho"]})
            matrix = np.full((4,len(levels)),np.nan)
            for j,(letter,names) in enumerate(data.manifest["formal_scan"].items()):
                for name in names[1:]:
                    vals = [r for r in rows if r["method"]==name and r["channel"]==ch]
                    control = [r for r in rows if r["method"]==FORMAL and r["channel"]==ch]
                    matrix[j,levels.index(data.runs[name]["rho_target"])]=100*(1-np.mean([float(r["mse"]) for r in vals])/
                                                                              np.mean([float(r["mse"]) for r in control]))
            labels = [f"{p} | {s['objective']}" for p,s in PLAN["positions"].items()]
            heatmap(matrix,labels,levels,f"Fig. 11 | Formal 600 | Historical test | seed 42 | {ch}",
                    "Target ρ", "Gain vs matched λ=0 (%)",out/f"diagnostics/fig11/formal/{ch}",formats)


def spectral_plots(data, out, formats):
    for case, paths in data.manifest["diagnostics"].items():
        fig, axes = plt.subplots(4, 2, figsize=(10,10), squeeze=False)
        for j,(letter,name) in enumerate(data.manifest["representatives"].items()):
            with np.load(data.root/paths[name], allow_pickle=False) as arrays:
                for lead in LEADS:
                    axes[j,0].plot(np.arange(1,33),arrays["corrector__sigma"][lead-1],label=f"Lead {lead}")
                    axes[j,1].plot(np.arange(1,33),arrays["corrector__cum_energy"][lead-1])
                axes[j,0].set_ylabel(f"{letter} | Singular value")
                axes[j,1].set_ylabel("Cumulative energy")
                axes[j,1].set_ylim(0,1.025)
        axes[0,0].legend(fontsize=7)
        fig.suptitle(f"Corrector spectrum | formal representative configurations | {case}")
        fig.tight_layout(rect=[0,0,1,.96])
        save(fig,out/f"diagnostics/spectra/{case}",formats)
    rows = table(data.root/"formal/test_by_lead_channel.csv")
    fig, axes = plt.subplots(2,2,figsize=(10,6),sharex=True)
    for j,ch in enumerate(CHANNELS):
        for letter,name in data.manifest["representatives"].items():
            selected = [r for r in rows if r["method"]==name and r["channel"]==ch]
            for k,key in enumerate(("directional_benefit","amplitude_cost")):
                axes[j,k].plot([int(r["lead"]) for r in selected],[float(r[key]) for r in selected],label=letter)
                axes[j,k].set_ylabel(ch)
                axes[j,k].grid(alpha=.2)
    axes[0,0].set_title("Directional benefit 2A")
    axes[0,1].set_title("Amplitude cost Q")
    axes[0,1].legend()
    for ax in axes[-1]:
        ax.set_xlabel("Lead")
    fig.tight_layout()
    save(fig,out/"diagnostics/direction_amplitude",formats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=ROOT, type=Path)
    parser.add_argument("--out", default=Path("reports/svd_position/complete_figures"), type=Path)
    parser.add_argument("--cases", nargs="+")
    parser.add_argument("--figures", nargs="+", type=int, default=list(range(1,12)))
    parser.add_argument("--formats", nargs="+", choices=["png","pdf"], default=["png","pdf"])
    parser.add_argument("--formal-only", action="store_true")
    parser.add_argument("--compact", action="store_true", help="Representative files for repository publication")
    args = parser.parse_args()
    data = Data(args.root)
    selected = set(args.figures)
    fields_figures(data,args.out,args.formats,args.cases or data.prior["cases"],
                   not args.formal_only,selected,args.compact)
    traces(data,args.out,args.formats,selected,not args.formal_only and not args.compact)
    series(data,args.out,args.formats,selected)
    maps(data,args.out,args.formats,selected)
    if 11 in selected:
        spectral_plots(data,args.out,args.formats)


if __name__ == "__main__":
    main()
