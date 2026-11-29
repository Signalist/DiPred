"""Paired physical comparisons and interactions on trajectory aggregates."""
from research.corrector_cross_window_spacetime.analysis import vector
from research.corrector_cross_window_spacetime.scoring import interval, paired
from research.corrector_transfer_diagnosis.development import keyed_table

from .protocol import OBJECTIVES, OUT, STRUCTURES, TERMS


def contrasts(book, frozen):
    cells=book.track_cells
    all_rows,leads,interactions,ablation=[],[],[],[]
    for scope,policy in sorted({key[:2] for key in cells}):
        arms={a for s,p,a in cells if (s,p)==(scope,policy)}
        tracks=sorted(cells[scope,policy,"Native"])
        def values(name,lead=None):
            return vector(cells,scope,policy,name,tracks,lead)

        def add(endpoint,arm,control):
            if {arm,control}<=arms:
                common=dict(split=scope,policy=policy,endpoint=endpoint,arm=arm,control=control)
                value=dict(common,**paired(values(arm),values(control)))
                all_rows.append(value)
                if endpoint=="P6":
                    ablation.append(value)
                for lead in range(1,21):
                    leads.append(dict(common,lead=lead,**paired(values(arm,lead),values(control,lead))))

        for objective in OBJECTIVES:
            add("P1",f"R-endpoint_{objective}",f"R-local_{objective}")
        for branch in STRUCTURES:
            for new in ("weak-RV","weak-RA","FLOW-A"):
                add("P2",f"{branch}_{new}",f"{branch}_J4")
                add("P3",f"{branch}_{new}",f"{branch}_legacy")
            add("legacy",f"{branch}_legacy",f"{branch}_J4")
            add("P4",f"{branch}_FLOW-A",f"{branch}_weak-RA")
            for method in ("legacy","weak-RV","weak-RA","FLOW-A"):
                group={f"{b}_{code}" for b in STRUCTURES for code in ("J4",method)}
                if group<=arms and branch==STRUCTURES[0]:
                    for i in (None,*range(1,21)):
                        dl=values("R-local_J4",i)-values(f"R-local_{method}",i)
                        de=values("R-endpoint_J4",i)-values(f"R-endpoint_{method}",i)
                        interactions.append(dict(split=scope,policy=policy,boundary=method,lead=i,
                                                 local_gain=float(dl.mean()),endpoint_gain=float(de.mean()),**interval(de-dl)))
        for t in TERMS:
            add("P6",f"R-endpoint_only-{t}","R-endpoint_MSE")
            add("P6",f"R-endpoint_drop-{t}","R-endpoint_J4")
        for t in ("R-local","R-endpoint"):
            add("P7",f"{t}_FLOW-A","CR0_FLOW-A")
        add("P7-control","CR0_FLOW-A","CR0_J4")
        choice="pressure" if scope.startswith("holdout_") else ("extended" if policy=="fixed" else "early_checkpoint")
        candidate=frozen["selections"][choice]["arm"]
        branch=candidate.split("_")[0]
        for ref in dict.fromkeys(("Native","S3","B_old","I0_MSE_500","IB_EN","ID_TM2","AE0_EN",
                                  "AE1_EN","CR-RP_old_J4",f"{branch}_MSE")):
            if ref!=candidate:
                add("P8",candidate,ref)
    score=[r for r in book.scores if r["arm"].split("_",1)[0] in STRUCTURES and r["arm"].rsplit("_",1)[-1] in OBJECTIVES]
    for file,rows in (("structure_boundary_matrix",score),("contrasts",all_rows),("lead_contrasts",leads),
                      ("interactions",interactions),("loss_ablation",ablation)):
        keyed_table(OUT/f"{file}.csv",rows)
