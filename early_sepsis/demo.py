"""Create random arrays locally for checking the training and inference interfaces."""

import argparse
from pathlib import Path

import numpy as np


def make_inputs(seed=42):
    rng = np.random.default_rng(seed)
    names = ["crp", "platelets", "lactate", "spo2", "creatinine", "bilirubin", "age"]
    split = np.repeat(["train", "val", "test"], [96, 32, 32])
    n = len(split)
    x = rng.lognormal(size=(n, 8, len(names))).astype(np.float32)
    x[rng.random(x.shape) < 0.4] = np.nan
    x[:, :, -1] = rng.integers(18, 65, (n, 1))
    ids = np.arange(n)
    # Unrelated to the measurements. These labels test execution only.
    return dict(
        X=x,
        y=ids % 2,
        split=split,
        visit_id=ids,
        patient_id=ids.copy(),
        feature_names=np.asarray(names),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **make_inputs())


if __name__ == "__main__":
    main()
