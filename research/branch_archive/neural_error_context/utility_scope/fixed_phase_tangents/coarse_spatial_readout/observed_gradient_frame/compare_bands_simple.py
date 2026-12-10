"""Report matched SimpleRes and fine-band neural forecasts on the same original files."""

import argparse

import pandas as pd

from fit_matched_simple import SIMPLE
from fit_phase import GZIP, save, trusted
from plot_gradient_probe import LABELS, render
from run_band_fit import BAND
from run_gradient_probe import HERE, OUT, PREVIOUS
from score_innovation_assay import METRICS, files
from score_phase_tangents import boot, gain
from stage_refinement_fields import filestamp

DESTINATION = HERE / "comparison"
FIELDMATCH = ["scope","fold","group","file","origin","boundary","rate","lead"]
STRONGER_SIMPLES = {"simple_refit":"simple_768", "simple_capacity":"simple_capacity_768"}


def run(folder):
    root = BAND / folder
    band = trusted(root,"physical_leads.csv.gz")
    simple = trusted(SIMPLE,"physical_leads.csv.gz")
    probe = trusted(OUT,"physical_leads.csv.gz")
    extra = PREVIOUS / "resolution_fit"
    measured_references = trusted(extra,"physical_leads.csv.gz")
    fitted = pd.read_csv(root/"physical_leads.csv.gz",low_memory=False).query(
        'checkpoint==384 and arm not in ["simple_refit","simple_capacity"]')
    canonical = pd.read_csv(SIMPLE/"physical_leads.csv.gz",low_memory=False)
    canonical = pd.concat([canonical.query('checkpoint==384'),
                           canonical.query('checkpoint==768').replace({"arm":STRONGER_SIMPLES})],
                           ignore_index=True)
    ordinary = pd.read_csv(OUT/"physical_leads.csv.gz",low_memory=False).query('arm=="history"')
    measured = pd.read_csv(extra/"physical_leads.csv.gz",low_memory=False).query(
        'role=="held" and checkpoint==384 and arm in ["frozen_strong","ordinary_ridge"]')
    # A prediction bound to a different origin, cadence, or file cannot enter the table.
    original = fitted.query('arm=="reference"')[FIELDMATCH+["mse"]].drop_duplicates()
    assert not original.duplicated(FIELDMATCH).any()
    for selected in (canonical,ordinary,measured):
        joined = selected.merge(original,on=FIELDMATCH,validate="many_to_one")
        assert len(joined) == len(selected)
    primary = pd.concat([fitted,canonical,ordinary,measured],ignore_index=True)
    assert not primary.duplicated(FIELDMATCH+["seed","arm"]).any()
    primary=primary.assign(first=primary.mse.where(primary.lead.eq(1)),
                           early5=primary.mse.where(primary.lead.le(5)),
                           late5=primary.mse.where(primary.lead.ge(16)))
    metrics=list(METRICS)+["energy","alignment","utility"]
    rows, absolute=[],[]
    references = ["reference","joint","mixed_coarse","simple_refit","simple_capacity","simple_768",
                  "simple_capacity_768","native","history","cartesian_signed","measured_detail",
                  "ordinary_ridge","frozen_strong","fine_no_auxiliary"]
    for scope, group in primary.groupby("scope"):
        per_file=files(group,["arm"],metrics)
        absolute.append(per_file.groupby("arm").mean().reset_index().assign(scope=scope))
        for metric in METRICS[:-1]:
            risks=per_file[metric].unstack("arm")
            for arm in ("fine","fine_no_auxiliary","cartesian_signed"):
                for ref in references:
                    if ref!=arm and ref in risks and risks[[arm,ref]].notna().all().all():
                        rows.append(dict(scope=scope,metric=metric,arm=arm,reference=ref,**boot(risks[[arm,ref]],gain)))
        r = per_file.mse.unstack("arm")
        for name, earlier in STRONGER_SIMPLES.items():
            rows.append(dict(scope=scope,metric="mse",arm=earlier,reference=name,**boot(r[[earlier,name]],gain)))
    root=DESTINATION/folder
    root.mkdir(parents=True,exist_ok=True)
    result=pd.DataFrame(rows)
    primary.to_csv(root/"physical_leads.csv.gz",index=False,compression=GZIP)
    result.to_csv(root/"paired.csv",index=False)
    pd.concat(absolute,ignore_index=True).to_csv(root/"absolute.csv",index=False)
    save(root, code=filestamp(__file__), simple_protocol=filestamp(HERE/"SIMPLE_PROTOCOL.md"),
         candidate=band["products"]["physical_leads.csv.gz"], simple=simple["products"]["physical_leads.csv.gz"],
         probe=probe["products"]["physical_leads.csv.gz"], measured=measured_references["products"]["physical_leads.csv.gz"],
         new_native_denoises=0,new_confirmation_opened=0)
    options={k:LABELS[k] for k in ("native","reference","cartesian_signed")}
    options.update(joint=("Joint neural head","#6e7570"),
                   fine=("Fine-only neural head","#d34932"),
                   simple_refit=("SimpleRes, matched steps","#8c7261"),
                   simple_capacity=("Capacity-matched SimpleRes","#545ec1"))
    render(root,root/"figures",options)
    print(result.query('metric=="mse" and arm=="fine"')[["scope","reference","effect_pct","file_lo","file_hi"]].to_string(index=False))


if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("band_folder",default="replication",nargs="?")
    run(cli.parse_args().band_folder)
