from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from early_sepsis.demo import make_inputs
from early_sepsis.train import read_data
from early_sepsis.transformer_model import FrozenTransformer, LATENT_DIM
from early_sepsis.transformer_train import run


def test_patient_leakage_is_rejected(tmp_path):
    sample = make_inputs()
    sample["patient_id"][-1] = sample["patient_id"][0]
    np.savez(tmp_path / "inputs.npz", **sample)
    with pytest.raises(ValueError, match="patient_id crosses"):
        read_data(tmp_path / "inputs.npz")


def test_frozen_predictions_match_training(tmp_path):
    sample = make_inputs()
    path = tmp_path / "inputs.npz"
    np.savez(path, **sample)
    run(
        SimpleNamespace(
            data=path,
            epochs=1,
            patience=1,
            batch_size=32,
            threads=1,
            seed=4,
            modes=["fusion_ltn"],
        ),
        tmp_path,
    )
    frozen = FrozenTransformer(tmp_path)
    x = sample["X"]
    names = sample["feature_names"]
    expected = pd.read_csv(tmp_path / "predictions.csv.gz")
    ids = expected.visit_id.to_numpy()
    np.testing.assert_allclose(
        frozen.score(x[ids], names), expected.fusion_ltn, atol=1e-6
    )
    z = frozen.represent(x, names)
    assert z.shape == (len(x), LATENT_DIM)
    with np.load(tmp_path / "embeddings.npz", allow_pickle=False) as saved:
        np.testing.assert_allclose(z, saved["ontology_embedding"], atol=1e-6)
    with pytest.raises(ValueError, match="order"):
        frozen.score(x, names[::-1])
