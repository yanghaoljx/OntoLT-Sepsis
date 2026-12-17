"""Input validation for preconstructed, patient-disjoint prediction windows."""

import numpy as np


def read_data(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {
            key: archive[key]
            for key in ("X", "y", "split", "visit_id", "patient_id", "feature_names")
        }
    x, y, names = data["X"], data["y"], data["feature_names"]
    if (
        x.ndim != 3
        or min(x.shape) < 1
        or x.dtype.kind != "f"
        or names.ndim != 1
        or names.dtype.kind != "U"
        or "age" not in names
        or data["split"].shape != (len(x),)
        or data["split"].dtype.kind != "U"
        or y.shape != (len(x),)
        or len(set(names)) != x.shape[2]
        or len(names) != x.shape[2]
    ):
        raise ValueError("Invalid input or feature dimensions")
    if np.isinf(x).any() or not np.isin(y, [0, 1]).all():
        raise ValueError("Use NaN for missing features and binary outcomes")
    split = data["split"].astype(str)
    if set(split) != {"train", "val", "test"}:
        raise ValueError("Three partitions named train, val and test are required")
    roles = {role: np.flatnonzero(split == role) for role in ("train", "val", "test")}
    for key in ("visit_id", "patient_id"):
        if (
            data[key].shape != y.shape
            or data[key].dtype.kind not in "iuU"
            or (np.char.strip(data[key].astype(str)) == "").any()
        ):
            raise ValueError(f"Invalid {key}")
        sets = [set(data[key][i]) for i in roles.values()]
        if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ValueError(f"{key} crosses a split")
    for role in ("train", "val"):
        if len(set(y[roles[role]])) != 2:
            raise ValueError(f"{role} requires both outcomes")
    return data, roles
