"""Test whether the predictable coordinate or the changing subspace limits the patch model."""
import argparse
import json

from flow import Native
from .data import Episodes, ROOT
from .source_patch_chart import ARMS, SOURCE_ASSET, SourceChart
from .train_signed_field import R, load as load_model, partitions, plan, train

TAG = "source_patch_chart"


def paths(arm, seed):
    stem = f"{TAG}_{arm}_{seed}"
    return ROOT/"weights"/(stem+".pt"), ROOT/"weights"/(stem+"_resume.pt"), R/(stem+"_curve.csv")


def load(arm,seed):
    model,ledger = load_model(arm,seed,SourceChart,paths)
    ledger["source_asset_sha256"] = bytes(model.asset_digest.cpu().tolist()).hex()
    return model,ledger


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed",type=int,default=42)
    parser.add_argument("--arms",nargs="+",choices=ARMS,default=ARMS)
    args=parser.parse_args()
    native=Native()
    fit,held=partitions(Episodes("dipred","fit"))
    asset=json.loads(SOURCE_ASSET.read_text())
    assert set(asset["fit_files"])=={r["file"] for r in fit.rows}
    schedule=plan(fit,args.seed)
    for arm in args.arms:
        train(native,fit,held,schedule,arm,args.seed,SourceChart,paths)
