"""Compile the local six-module RDF catalogue into masked, per-bin evidence.

Groundings are directional research scores relative to training encounters of
similar age. Neural predicates and their differentiable LTN loss are defined in
transformer_model.py. No outcome data or patient identifiers are accepted here.
"""

from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np
from rdflib import Graph, Namespace
from rdflib.namespace import RDFS

NS = Namespace("https://example.org/onto-sepsis/early-warning#")
DEFAULT_ONTOLOGY = Path(__file__).resolve().parents[1] / "ontology" / "early_warning"


def _name(iri):
    return str(iri).rsplit("#", 1)[-1]


def read_catalogue(path=None):
    directory = Path(path) if path else DEFAULT_ONTOLOGY
    graph = Graph()
    digest = sha256()
    files = sorted(directory.glob("*.ttl"))
    if len(files) != 6:
        raise ValueError(f"Expected six ontology modules in {directory}")
    for file in files:
        raw = file.read_bytes()
        digest.update(file.name.encode() + b"\0" + raw)
        graph.parse(data=raw, format="turtle")
    domain_names = sorted(_name(s) for s in graph.subjects(NS.EvidenceDomain, None))
    patterns = sorted(set(graph.subjects(NS.allOfDomain, None)), key=str)
    concepts = domain_names + [_name(p) for p in patterns]
    if len(set(concepts)) != len(concepts):
        raise ValueError("Duplicate concept names in RDF")
    conjunctions = []
    for pattern in patterns:
        operands = sorted(
            concepts.index(_name(n)) for n in graph.objects(pattern, NS.allOfDomain)
        )
        if len(operands) < 2 or any(i >= len(domain_names) for i in operands):
            raise ValueError(
                "A concurrent pattern requires at least two measured evidence domains"
            )
        conjunctions.append((concepts.index(_name(pattern)), operands))
    channels = {}
    for node, feature in graph.subject_objects(NS.featureName):
        key = str(feature)
        if key in channels:
            raise ValueError(f"Duplicate report channel {key}")
        direction = str(graph.value(node, NS.direction))
        if direction not in ("low", "high", "either"):
            raise ValueError(f"Invalid direction for {key}")
        channels[key] = dict(
            node=_name(node),
            domain=concepts.index(_name(graph.value(node, NS.supportsDomain))),
            direction=direction,
            unit=str(graph.value(node, NS.unit)),
            specimen=str(graph.value(node, NS.specimen)),
            source_label=str(graph.value(node, NS.sourceLabel)),
            modality=_name(graph.value(node, RDFS.subClassOf)),
            status=str(graph.value(node, NS.mappingStatus)),
            adults_only=bool(graph.value(node, NS.adultOnly)),
        )
    root = NS.ClinicalObservation
    return dict(
        schema="six-modules-v1",
        ontology_sha256=digest.hexdigest(),
        names=concepts,
        conjunctions=conjunctions,
        channels=channels,
        age_bands=[int(x) for x in graph.items(graph.value(root, NS.ageBands))],
        low=float(graph.value(root, NS.qLower)),
        high=float(graph.value(root, NS.qUpper)),
        width_iqr=float(graph.value(root, NS.tauIQR)),
        min_visits=int(graph.value(root, NS.minEncounters)),
    )


def _calibration(encounter_values, direction, settings):
    q_low, q1, center, q3, q_high = np.quantile(
        encounter_values, [settings["low"], 0.25, 0.5, 0.75, settings["high"]]
    )
    sides = []
    for sign, quantile in ((-1, q_low), (1, q_high)):
        if (direction == "low" and sign == 1) or (direction == "high" and sign == -1):
            continue
        spread = sign * (quantile - center)
        if not spread:
            # At a laboratory reporting floor or ceiling the median may coincide
            # with a tail quantile. Don't treat everyone at that value as abnormal.
            positive = sign * (encounter_values - center)
            positive = positive[positive > 0]
            if len(positive) < 5:
                continue
            spread = np.median(positive)
        width = max(settings["width_iqr"] * (q3 - q1), 0.05 * spread)
        if spread > 0 and width > 0:
            sides.append(
                dict(
                    sign=sign, cutoff=float(center + sign * spread), width=float(width)
                )
            )
    return dict(n_visits=len(encounter_values), median=float(center), sides=sides)


class ClinicalOntology:
    """Frozen training grounding with explicit masks and graph-directed conjunctions."""

    def __init__(self, state):
        self._state = state
        self.names = list(state["catalogue"]["names"])
        self.concept_names = self.names
        self.feature_names = list(state["feature_names"])
        self.conjunctions = [
            (int(parent), list(children))
            for parent, children in state["catalogue"]["conjunctions"]
        ]
        # The conjunction implies each component, not the converse.
        self.edges = [
            (parent, child)
            for parent, children in self.conjunctions
            for child in children
        ]
        self._bands = state["catalogue"]["age_bands"]

    @classmethod
    def fit(cls, raw_x_train, feature_names, ontology_path=None):
        x = np.asarray(raw_x_train)
        feature_names = [str(n) for n in feature_names]
        if (
            x.ndim != 3
            or x.shape[-1] != len(feature_names)
            or len(set(feature_names)) != len(feature_names)
        ):
            raise ValueError("Expected [encounter,time,unique feature] training data")
        catalogue = read_catalogue(ontology_path)
        bands = catalogue["age_bands"]
        ages = x[:, -1, feature_names.index("age")]
        fitted = {}
        for name, spec in catalogue["channels"].items():
            if name not in feature_names or spec["status"] == "schemaOnly":
                continue
            values = x[:, :, feature_names.index(name)]
            observed = np.isfinite(values).any(axis=1)
            med = np.full(len(values), np.nan)
            if observed.any():
                med[observed] = np.nanmedian(
                    np.where(np.isfinite(values[observed]), values[observed], np.nan),
                    axis=1,
                )
            fitted[name] = []
            for lo, hi in zip(bands, bands[1:]):
                eligible = med[(ages >= lo) & (ages < hi) & observed]
                calibration = {"n_visits": len(eligible), "sides": []}
                if (not spec["adults_only"] or lo >= 18) and len(eligible) >= catalogue[
                    "min_visits"
                ]:
                    calibration = _calibration(eligible, spec["direction"], catalogue)
                fitted[name].append(calibration)
        if not any(g["sides"] for groups in fitted.values() for g in groups):
            raise ValueError("No train-supported empirical groundings")
        return cls(
            dict(feature_names=feature_names, catalogue=catalogue, fitted=fitted)
        )

    def to_dict(self):
        return deepcopy(self._state)

    @classmethod
    def from_dict(cls, saved):
        if saved["catalogue"]["schema"] != "six-modules-v1":
            raise ValueError("Unknown ontology schema")
        return cls(deepcopy(saved))

    def transform(self, raw_x):
        x = np.asarray(raw_x)
        if x.ndim != 3 or x.shape[-1] != len(self.feature_names):
            raise ValueError("Expected the archived feature order and width")
        out = np.zeros((*x.shape[:2], len(self.names)), np.float32)
        known = np.zeros(out.shape, bool)
        ages = x[:, -1, self.feature_names.index("age")]
        for b, (lo, hi) in enumerate(zip(self._bands, self._bands[1:])):
            rows = np.flatnonzero((ages >= lo) & (ages < hi))
            if not len(rows):
                continue
            local = out[rows]
            mask = known[rows]
            for name, groups in self._state["fitted"].items():
                group = groups[b]
                if not group["sides"]:
                    continue
                v = x[rows, :, self.feature_names.index(name)].astype(
                    np.float64, copy=False
                )
                ok = np.isfinite(v)
                if not ok.any():
                    continue
                d = self._state["catalogue"]["channels"][name]["domain"]
                mask[:, :, d] |= ok
                for s in group["sides"]:
                    z = np.clip(s["sign"] * (v - s["cutoff"]) / s["width"], -40, 40)
                    center_z = np.clip(
                        s["sign"] * (group["median"] - s["cutoff"]) / s["width"],
                        -40,
                        40,
                    )
                    base = 1 / (1 + np.exp(-center_z))
                    score = ((1 / (1 + np.exp(-z))) - base) / (1 - base)
                    np.maximum(
                        local[:, :, d], np.where(ok, score, 0), out=local[:, :, d]
                    )
            out[rows], known[rows] = local, mask
        for parent, children in self.conjunctions:
            known[:, :, parent] = known[:, :, children].all(axis=2)
            out[:, :, parent] = np.where(
                known[:, :, parent], out[:, :, children].min(axis=2), 0
            )
        return out, known
