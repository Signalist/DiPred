"""Match residual readout training while replacing only the fit-time frozen point."""

from pathlib import Path

from kinematics_data import digest
import run_innovations as runner


def main(seed):
    base = runner.RUNS/str(seed)
    config = runner.read_json(base/"lock.json")
    denominator = {int(rate):v for rate,v in config["norm"].items()}
    assert not config["fit_in_fold"]

    def unchanged_scale(part):
        idx = part["index"]
        values = part["inputs"].center.new_tensor(idx.rate.map(denominator).to_numpy())
        return denominator,values

    runner.fit_scale = unchanged_scale
    runner.main(seed,in_fit=True)
    pin = runner.RUNS/f"in_fit_{seed}"
    comparison = runner.read_json(pin/"lock.json")
    for k in ("seed","norm","draws","counts","old_motion_archive","frozen_methods","frozen_mse_difference"):
        assert comparison[k]==config[k]
    assert comparison["fit_in_fold"]
    runner.write(pin/"exposure_receipt.json",dict(code=digest(Path(__file__)),seed=seed,
        in_fit=digest(pin/"receipt.json"),out_of_fold=digest(base/"receipt.json"),loss_scale_source="same out-of-fold scale",
        frozen_evaluation_identical=True,new_native_denoises=0,independent_confirmation_opened=0))


if __name__=="__main__":
    main(42)
