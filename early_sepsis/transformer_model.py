"""Temporal Transformer with a separable, evidence-derived encounter representation."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .model import encode


MODES = ("transformer", "fusion", "fusion_ltn")
# Auxiliary experiments use the same risk head as the temporal baseline.
AUXILIARY_MODES = ("logic_only", "concept_only")
WIDTH = 48
LATENT_DIM = 16
RECONSTRUCTION_WEIGHT = 0.25
VARIANCE_WEIGHT = 0.01
LOGIC_WEIGHT = 0.15


class SepsisTransformer(nn.Module):
    """Use a CLS token over elapsed-time bins and an optional ontology vector."""

    def __init__(self, n_features, bins, concepts, mode):
        super().__init__()
        if mode not in MODES + AUXILIARY_MODES:
            raise ValueError(mode)
        self.mode = mode
        self.bins = bins
        self.concepts = concepts
        self.project = nn.Linear(2 * n_features, WIDTH)
        self.cls = nn.Parameter(torch.zeros(1, 1, WIDTH))
        self.position = nn.Parameter(torch.empty(1, bins + 1, WIDTH))
        nn.init.normal_(self.position, std=0.02)
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                WIDTH,
                4,
                2 * WIDTH,
                dropout=0.1,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(2)
        )
        self.norm = nn.LayerNorm(WIDTH)
        self.predict = nn.Linear(WIDTH, 1)
        if mode in AUXILIARY_MODES:
            self.concept_head = nn.Linear(WIDTH, concepts)
        elif mode != "transformer":
            self.embed = nn.Sequential(
                nn.Linear(2 * bins * concepts, 64), nn.GELU(), nn.Linear(64, LATENT_DIM)
            )
            self.decode = nn.Linear(LATENT_DIM, bins * concepts)
            self.fuse = nn.Sequential(
                nn.Linear(WIDTH + LATENT_DIM, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1)
            )
            # Start every candidate at the identical backbone prediction.
            nn.init.zeros_(self.fuse[-1].weight)
            nn.init.zeros_(self.fuse[-1].bias)

    def ontology_vector(self, evidence, known):
        observed = known.any(dim=(1, 2))
        inputs = torch.cat([torch.where(known, evidence, 0.0), known.float()], dim=-1)
        z = self.embed(inputs.flatten(1)) * observed[:, None]
        return z

    def forward(self, x, evidence=None, known=None):
        h = torch.cat([self.cls.expand(len(x), -1, -1), self.project(x)], dim=1)
        h = h + self.position
        for layer in self.layers:
            h = layer(h)
        if self.mode in AUXILIARY_MODES:
            # Decode each historical bin without feeding its concepts to the
            # risk predictor. The only connection is the shared Transformer.
            logit = self.predict(self.norm(h[:, 0])).squeeze(-1)
            decoded = self.concept_head(self.norm(h[:, 1:])).sigmoid()
            return logit, None, decoded
        h = self.norm(h[:, 0])
        logit = self.predict(h).squeeze(-1)
        if self.mode == "transformer":
            return logit, None, None
        z = self.ontology_vector(evidence, known)
        residual = self.fuse(torch.cat([h, z], dim=-1)).squeeze(-1)
        observed = known.any(dim=(1, 2))
        decoded = self.decode(z).view(-1, self.bins, self.concepts).sigmoid()
        return logit + residual * observed, z, decoded


def concept_loss(decoded, target, known):
    """Average the masked MSE over concepts represented in this batch."""
    count = known.sum(dim=(0, 1))
    mse = ((decoded - target).square() * known).sum(dim=(0, 1)) / count.clamp_min(1)
    return (mse * (count > 0)).sum() / (count > 0).sum().clamp_min(1)


def representation_loss(
    z, decoded, target, known, reconstruction_weight=RECONSTRUCTION_WEIGHT
):
    """Balance measured concept channels and discourage collapse on supported windows."""
    reconstruction = concept_loss(decoded, target, known)
    supported = z[known.any(dim=(1, 2))]
    spread = z.new_zeros(())
    if len(supported) > 1:
        sd = (supported.var(0, unbiased=False) + 1e-4).sqrt()
        spread = F.relu(0.25 - sd).mean()
    return reconstruction_weight * reconstruction + VARIANCE_WEIGHT * spread


def rule_errors(decoded, known, edges, conjunctions, names=None):
    """Within-bin Lukasiewicz implication violation; all operands must be observable.

    Each child -> parent edge contributes max(0, child-parent). A conjunction
    consequent contributes max(0, min(antecedents)-consequent). The ontology
    supplies reverse projections for a conjunction that defines an equivalence.
    """
    label = str if names is None else names.__getitem__
    for child, parent in edges:
        yield (
            label(child) + " -> " + label(parent),
            F.relu(decoded[..., child] - decoded[..., parent]),
            known[..., child] & known[..., parent],
        )
    for parent, children in conjunctions:
        yield (
            " & ".join(map(label, children)) + " -> " + label(parent),
            F.relu(decoded[..., children].amin(dim=-1) - decoded[..., parent]),
            known[..., children].all(dim=-1) & known[..., parent],
        )


def ontology_loss(decoded, known, ontology):
    """Masked universal p=2 violation per axiom; unsupported axioms have no gradient."""
    total = decoded.new_zeros(())
    active = decoded.new_zeros(())
    for _, gap, mask in rule_errors(
        decoded, known, ontology.edges, ontology.conjunctions
    ):
        n = mask.sum()
        # Smooth at zero to give finite gradients at exact agreement.
        violation = ((gap.square() * mask).sum() / n.clamp_min(1) + 1e-10).sqrt() - 1e-5
        total = total + violation * (n > 0)
        active = active + (n > 0)
    return total / active.clamp_min(1)


class FrozenTransformer:
    """Supply the raw-unit tensor and its feature names in their training order."""

    def __init__(self, run_dir, mode="fusion_ltn"):
        from .clinical_ontology import ClinicalOntology

        folder = Path(run_dir)
        self.mode = mode
        with np.load(folder / "scaler.npz") as archive:
            self.feature_names = archive["feature_names"].tolist()
            self.bins = int(archive["bins"])
            self.center = torch.from_numpy(archive["center"])
            self.scale = torch.from_numpy(archive["scale"])
        self.ontology = ClinicalOntology.from_dict(
            json.loads((folder / "ontology.json").read_text())
        )
        self.model = SepsisTransformer(
            len(self.feature_names), self.bins, len(self.ontology.names), mode
        )
        self.model.load_state_dict(
            torch.load(folder / (mode + ".pt"), weights_only=True, map_location="cpu")
        )
        self.model.eval()

    def _check(self, x, feature_names):
        if list(feature_names) != self.feature_names:
            raise ValueError("Input feature names or order differ from training")
        if (
            x.ndim != 3
            or x.shape[1:] != (self.bins, len(self.feature_names))
            or np.isinf(x).any()
        ):
            raise ValueError(
                "Expected [N,T,F] raw-unit data with NaN for missing measurements"
            )

    @torch.inference_mode()
    def _infer(self, x, feature_names, embedding):
        if embedding and self.mode not in ("fusion", "fusion_ltn"):
            raise ValueError("This Transformer has no ontology embedding")
        x = np.asarray(x, dtype=np.float32)
        self._check(x, feature_names)
        if not len(x):
            return np.empty((0, LATENT_DIM) if embedding else (0,), np.float32)
        result = []
        for start in range(0, len(x), 512):
            raw = x[start : start + 512]
            evidence = known = None
            if self.mode in ("fusion", "fusion_ltn"):
                values, mask = self.ontology.transform(raw)
                evidence, known = (
                    torch.from_numpy(values).float(),
                    torch.from_numpy(mask).bool(),
                )
            if embedding:
                result.append(self.model.ontology_vector(evidence, known).numpy())
            else:
                encoded = encode(torch.from_numpy(raw), self.center, self.scale)
                result.append(self.model(encoded, evidence, known)[0].sigmoid().numpy())
        return np.concatenate(result)

    def score(self, x, feature_names):
        return self._infer(x, feature_names, False)

    def represent(self, x, feature_names):
        return self._infer(x, feature_names, True)
