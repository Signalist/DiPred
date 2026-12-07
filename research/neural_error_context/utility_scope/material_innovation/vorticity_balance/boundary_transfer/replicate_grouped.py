"""Match two further seeds on the registered group folds."""
from pathlib import Path

import pandas as pd

from acquire_poitiers import sha_file, write
import fit_grouped as initial
from run_innovations import read_json
from score_external import GZIP

OUT = initial.ROOT / "grouped_replication"
ARMS = ("local_native", "local_history")
SEEDS = (7, 109)


def main():
    initial.configure()
    initial.torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True)
    all_ = initial.data()
    pilot = initial.OUT / "receipt.json"
    pilot_definition = initial.OUT / "definition.json"
    assert sha_file(pilot_definition) == read_json(pilot)["definition"]
    definition = OUT / "definition.json"
    spec = dict(code=sha_file(__file__), train=sha_file(Path(initial.__file__)), pilot=sha_file(pilot),
                protocol=sha_file(initial.ROOT / "REPLICATION.md"), arms=list(ARMS), extra_seeds=list(SEEDS),
                source_frames=initial.verify(all_))
    if definition.exists():
        assert read_json(definition) == spec
    else:
        write(definition, spec)
    lock = sha_file(definition)
    packs = all_["sim_fit"], all_["measured"]
    numeric, measured = (pd.DataFrame(p["rows"]) for p in packs)
    rows = []
    fits = {}
    updates = 0
    for seed in SEEDS:
        initial.SEED = seed
        for fold, groups in enumerate(initial.FOLDS):
            order = initial.schedule(numeric, measured, fold)
            assert all(str(measured.loc[j, "group"]) not in groups for _, index in order for j in index)
            indices = {r: list(range(len(all_[r]["rows"]))) for r in ("sim_validation", "new_forcing")}
            indices["measured"] = measured[measured.group.astype(str).isin(groups)].index.tolist()
            for arm in ARMS:
                key = f"{seed}/{fold}/{arm}"
                path = OUT / key
                updates += initial.train(packs, order, arm, path, lock)
                fits[key] = sha_file(path / "receipt.json")
                for step in initial.STEPS:
                    model = initial.restore(path, step)
                    for role, valid in indices.items():
                        pack = all_[role]
                        point = initial.forecast(pack, valid, arm, model)
                        rows.extend(initial.physical(pack, valid, point, role, arm, step, fold))
                print(seed, fold, arm, "fit and scored", flush=True)
    q = pd.DataFrame(rows)
    keys = ["role", "file", "boundary", "rate", "seed", "fold", "checkpoint", "arm"]
    assert not q.duplicated(keys + ["lead"]).any() and q.groupby(keys).lead.nunique().eq(20).all()
    q = q.assign(first=q.mse.where(q.lead.eq(1)), early5=q.mse.where(q.lead.le(5)), late5=q.mse.where(q.lead.ge(16)))
    path = OUT / "physical_leads.csv.gz"
    q.to_csv(path, index=False, compression=GZIP)
    write(OUT / "receipt.json", dict(definition=lock, fits=fits, rows=len(q),
          committed_updates=sum(read_json(OUT / k / "receipt.json")["updates"] for k in fits), executed_this_invocation=updates,
          new_native_denoises=0, new_confirmation_opened=0, products={path.name: sha_file(path)}))


if __name__ == "__main__":
    main()
