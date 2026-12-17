from types import SimpleNamespace

import numpy as np
import torch

from early_sepsis.transformer_model import (
    SepsisTransformer,
    ontology_loss,
    representation_loss,
)


def test_ontology_inequality_respects_observation_domains():
    ontology = SimpleNamespace(edges=[(2, 0), (2, 1)], conjunctions=[(2, [0, 1])])
    known = torch.ones(2, 1, 3, dtype=torch.bool)
    good = torch.tensor([[[0.7, 0.6, 0.6]], [[0.2, 0.9, 0.2]]])
    assert ontology_loss(good, known, ontology).abs().item() < 1e-6
    bad = good.clone()
    bad[0, 0, 2] = 0.1
    bad.requires_grad_()
    loss = ontology_loss(bad, known, ontology)
    assert loss.item() > 0
    loss.backward()
    assert bad.grad[0, 0, 2] < 0
    known[0, 0, 2] = False
    assert ontology_loss(bad.detach(), known, ontology).abs().item() < 1e-6


def test_unsupported_concepts_do_not_change_embedding_and_have_no_reconstruction_gradient():
    model = SepsisTransformer(2, 2, 2, "fusion_ltn").eval()
    known = torch.tensor(
        [[[True, False], [False, False]], [[False, False], [False, False]]]
    )
    evidence = torch.ones((2, 2, 2)) * 0.3
    noisy = torch.where(known, evidence, torch.full_like(evidence, float("nan")))
    z = model.ontology_vector(evidence, known)
    np.testing.assert_equal(
        model.ontology_vector(noisy, known).detach().numpy(), z.detach().numpy()
    )
    assert torch.all(z[1] == 0)
    decoded = torch.full_like(evidence, 0.5, requires_grad=True)
    reconstruction = representation_loss(z, decoded, evidence, known)
    reconstruction.backward()
    assert torch.all(decoded.grad[~known] == 0)


def test_matched_backbone_initial_predictions():
    torch.manual_seed(42)
    base = SepsisTransformer(2, 2, 2, "transformer").eval()
    torch.manual_seed(42)
    fusion = SepsisTransformer(2, 2, 2, "fusion").eval()
    x = torch.randn(3, 2, 4)
    evidence = torch.rand(3, 2, 2)
    known = torch.ones_like(evidence, dtype=torch.bool)
    with torch.no_grad():
        predicted, z, decoded = fusion(x, evidence, known)
        torch.testing.assert_close(base(x)[0], predicted)
    assert z.shape == (3, 16) and decoded.shape == evidence.shape
