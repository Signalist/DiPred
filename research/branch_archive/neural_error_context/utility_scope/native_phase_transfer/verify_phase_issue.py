"""Reissue two registered development inputs and compare the independent CLI path."""

from phase_regime_data import ROOT, activity

import pandas as pd
import torch

from audit_coverage import OUT as COVERAGE
from episode_data import Support
from fit_phase import OUT as POINT, package, save, trusted
from history_basis import native_defaults
from issue_phase import issue, load_head
from kinematics_data import device, digest
from phase_corrector import predict
from revision_data import ReferenceIssue

OUT = ROOT/"online"


def run():
    OUT.mkdir(exist_ok=True)
    fixed = trusted(COVERAGE,"source_anchor_selection.csv")
    reference,auxiliary = ReferenceIssue(),Support()
    rows,arrays,receipt = activity(auxiliary)
    evidence = []
    weight = POINT/"42"/"aligned"/"step480.pt"
    for domain in ("rayleigh_benard","source"):
        case = rows[rows.phase.eq("development") & rows.domain.eq(domain)].iloc[0]
        i = case.name
        d = {k:v[i:i+1] for k,v in arrays.items()}
        cached = package(d,rows.iloc[[i]],fixed["anchor"])
        original = predict(load_head(weight,cached),cached,"aligned")
        real,denoises,seconds = issue(d["x"],int(case.rate),42,support=auxiliary,reference=reference)
        assert denoises==4
        rms = float((real-original).square().mean().sqrt())
        scale = float(original.square().mean().sqrt())
        assert rms/max(scale,1e-5)<.002
        evidence.append(dict(domain=domain,file=case.file,member=case.member,origin=case.origin,rate=case.rate,
                             denoises=denoises,input_sha=case.input_sha256,rms=rms,relative_rms=rms/max(scale,1e-5),
                             seconds=seconds))
    report = pd.DataFrame(evidence)
    report.to_csv(OUT/"replay.csv",index=False)
    save(OUT,case_source=receipt,issue_script=digest(ROOT/"issue_phase.py"),code=digest(ROOT/"verify_phase_issue.py"),
         weights=digest(weight),new_native_denoises=8,confirmed_original_files_opened=0)
    print(report[["domain","file","denoises","rms","relative_rms","seconds"]].round(8).to_string(index=False))


if __name__=="__main__":
    device()
    native_defaults()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    run()
