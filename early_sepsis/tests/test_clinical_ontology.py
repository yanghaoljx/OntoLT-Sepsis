import json

import numpy as np
import pytest

from early_sepsis.clinical_ontology import ClinicalOntology, read_catalogue


def fixture():
    # Fit one calibration in each of two age bands. The deliberately different
    # age-specific lactate levels allow independent checking of stratum selection.
    n = 90
    index = np.arange(n)
    age = np.where(index < n // 2, 9, 40)
    values = np.column_stack(
        [index % 45 + (age == 9) * 60, index % 45 + 50, 100 + index % 45, age]
    ).astype(float)
    names = ["lactate", "spo2", "egfr", "age"]
    return ClinicalOntology.fit(values[:, None, :], names), names


def test_unknown_and_contemporaneous_conjunction():
    g, _ = fixture()
    raw = np.array(
        [
            [
                [1000, np.nan, np.nan, 40],
                [np.nan, 1, np.nan, 40],
                [1000, 1, np.nan, 40],
                [np.nan, np.nan, np.nan, 40],
            ]
        ]
    )
    value, known = g.transform(raw)
    p, r, k = map(
        g.names.index,
        [
            "HypoperfusionFinding",
            "RespiratoryDysfunctionFinding",
            "PerfusionOxygenation",
        ],
    )
    assert known[0, :, k].tolist() == [False, False, True, False]
    assert value[0, 2, k] == min(value[0, 2, p], value[0, 2, r]) > 0.9
    assert not known[0, 3].any()
    assert np.all(value[~known] == 0)
    assert (k, p) in g.edges and (k, r) in g.edges and (p, k) not in g.edges
    assert "InfectionEvidence" not in g.names and "SepsisEpisode" not in g.names


def test_age_stratification_sparse_and_round_trip():
    g, _ = fixture()
    raw = np.array(
        [[[64, 70, 1, 40]], [[64, 70, 1, 9]], [[64, 70, 1, 75]], [[64, 70, 1, np.nan]]]
    )
    y, known = g.transform(raw)
    p = g.names.index("HypoperfusionFinding")
    k = g.names.index("RenalDysfunctionFinding")
    assert y[0, 0, p] > 0.9 and y[1, 0, p] == 0
    assert known[0, 0, k] and not known[1, 0, k]
    assert not known[2:].any()
    restored = ClinicalOntology.from_dict(json.loads(json.dumps(g.to_dict())))
    z, m = restored.transform(raw)
    np.testing.assert_array_equal(z, y)
    np.testing.assert_array_equal(m, known)
    with pytest.raises(ValueError, match="width"):
        g.transform(raw[:, :, :-1])


def test_no_hidden_label_or_admin_features():
    catalogue = read_catalogue()
    keys = set(catalogue["channels"])
    assert not keys & {
        "visit_id",
        "patient_id",
        "reference_time",
        "discharge_time",
        "label",
        "sepsis",
        "department",
    }
    assert len(catalogue["conjunctions"]) == 3
    for label in ["troponin_t", "hs_troponin_t", "urine_rbc_hpf", "inr"]:
        assert catalogue["channels"][label]["specimen"]
        assert catalogue["channels"][label]["unit"]
