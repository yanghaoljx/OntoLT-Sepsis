"""Train OntoLT-Sepsis, with optional architectural ablations."""

import argparse
import copy
import hashlib
import json
import platform
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from torch.nn import functional as F

from .model import encode, fit_scaler
from .train import read_data
from .transformer_model import (
    AUXILIARY_MODES,
    LATENT_DIM,
    LOGIC_WEIGHT,
    MODES,
    RECONSTRUCTION_WEIGHT,
    VARIANCE_WEIGHT,
    SepsisTransformer,
    concept_loss,
    ontology_loss,
    representation_loss,
    rule_errors,
)


def encode_evidence(ontology, raw):
    inputs, masks = [], []
    for start in range(0, len(raw), 4096):
        values, known = ontology.transform(raw[start : start + 4096])
        values, known = np.asarray(values, np.float32), np.asarray(known, bool)
        if known.shape != values.shape or values.shape != (
            len(raw[start : start + 4096]),
            raw.shape[1],
            len(ontology.names),
        ):
            raise ValueError("Malformed ontology output")
        if not np.isfinite(values[known]).all() or np.any(
            (values[known] < 0) | (values[known] > 1)
        ):
            raise ValueError("Known ontology supports must lie in [0,1]")
        inputs.append(np.where(known, values, 0.0))
        masks.append(known)
    return torch.from_numpy(np.concatenate(inputs)), torch.from_numpy(
        np.concatenate(masks)
    )


@torch.inference_mode()
def infer(model, x, evidence, known, rows, batch, return_embeddings=False):
    model.eval()
    probs, latents, decoded = [], [], []
    for chunk in range(0, len(rows), batch):
        idx = rows[chunk : chunk + batch]
        if model.mode in AUXILIARY_MODES:
            logits, z, c = model(x[idx])
        else:
            logits, z, c = model(x[idx], evidence[idx], known[idx])
        probs.append(logits.sigmoid().numpy())
        if return_embeddings:
            if z is not None:
                latents.append(z.numpy())
            if c is not None:
                decoded.append(c.numpy())
    return (
        np.concatenate(probs),
        (np.concatenate(latents) if latents else None),
        (np.concatenate(decoded) if decoded else None),
    )


def fit(
    mode,
    x,
    y,
    roles,
    evidence,
    known,
    ontology,
    args,
    *,
    reconstruction_weight=RECONSTRUCTION_WEIGHT,
    logic_weight=LOGIC_WEIGHT,
    reconstruction_target=None,
):
    if reconstruction_target is None:
        reconstruction_target = evidence
    torch.manual_seed(args.seed)
    model = SepsisTransformer(x.shape[2] // 2, x.shape[1], len(ontology.names), mode)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0008, weight_decay=0.01)
    order_rng = np.random.default_rng(args.seed)
    # Identical shuffled batches and Transformer dropout stream for every candidate.
    torch.manual_seed(args.seed + 1)
    best = -np.inf
    best_state = None
    history = []
    ntrain = len(roles["train"])
    for epoch in range(1, args.epochs + 1):
        model.train()
        order = order_rng.permutation(roles["train"])
        total = np.zeros(3)
        for start in range(0, ntrain, args.batch_size):
            i = order[start : start + args.batch_size]
            if mode in AUXILIARY_MODES:
                logits, z, c = model(x[i])
            else:
                logits, z, c = model(x[i], evidence[i], known[i])
            bce = F.binary_cross_entropy_with_logits(logits, y[i])
            aux = bce.new_zeros(())
            logic = bce.new_zeros(())
            if z is not None:
                aux = representation_loss(
                    z, c, reconstruction_target[i], known[i], reconstruction_weight
                )
            elif mode in AUXILIARY_MODES:
                aux = reconstruction_weight * concept_loss(
                    c, reconstruction_target[i], known[i]
                )
            if mode in ("fusion_ltn", "logic_only"):
                logic = logic_weight * ontology_loss(c, known[i], ontology)
            optimizer.zero_grad()
            (bce + aux + logic).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total += len(i) * np.array([bce.item(), aux.item(), logic.item()])
        val = roles["val"]
        p, _, _ = infer(model, x, evidence, known, val, args.batch_size)
        ap = average_precision_score(y[val].numpy(), p)
        history.append(
            dict(
                epoch=epoch,
                val_ap=float(ap),
                bce=total[0] / ntrain,
                representation_term=total[1] / ntrain,
                logic_term=total[2] / ntrain,
            )
        )
        if ap > best:
            best = float(ap)
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
        if epoch - best_epoch >= args.patience:
            break
    model.load_state_dict(best_state)
    print(f"{mode} selected epoch {best_epoch}, validation AP {best:.4f}", flush=True)
    return model, dict(
        selected_epoch=best_epoch,
        val_ap=best,
        history=history,
        parameters=sum(p.numel() for p in model.parameters()),
    )


def audit_decoding(mode, split_names, evidence, known, decoded, ontology):
    rows = []
    c = torch.from_numpy(decoded)
    for split in np.unique(split_names):
        idx = np.flatnonzero(split_names == split)
        for name, gap, mask in rule_errors(
            c[idx], known[idx], ontology.edges, ontology.conjunctions, ontology.names
        ):
            measured = gap[mask].numpy()
            rows.append(
                dict(
                    model=mode,
                    split=split,
                    rule=name,
                    scope="within_bin",
                    supported_bins=len(measured),
                    mean_violation=np.mean(measured) if len(measured) else np.nan,
                    rms_violation=(
                        np.sqrt(np.mean(measured**2)) if len(measured) else np.nan
                    ),
                )
            )
        for j, name in enumerate(ontology.names):
            mask = known[idx, :, j]
            residual = (evidence[idx, :, j] - c[idx, :, j])[mask].numpy()
            rows.append(
                dict(
                    model=mode,
                    split=split,
                    rule=name,
                    scope="grounding",
                    supported_bins=len(residual),
                    mean_violation=np.abs(residual).mean() if len(residual) else np.nan,
                    rms_violation=(
                        np.sqrt(np.mean(residual**2)) if len(residual) else np.nan
                    ),
                )
            )
    return rows


def run(args, output):
    from .clinical_ontology import ClinicalOntology

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    data, roles = read_data(args.data)
    raw = data["X"].astype(np.float32, copy=False)
    feature_names = data["feature_names"].tolist()
    tr = roles["train"]
    center, scale = fit_scaler(raw, tr)
    np.savez(
        output / "scaler.npz",
        center=center,
        scale=scale,
        feature_names=data["feature_names"],
        bins=raw.shape[1],
    )
    ontology = ClinicalOntology.fit(raw[tr], feature_names)
    if not ontology.edges and not ontology.conjunctions:
        raise ValueError("The ontology contains no executable relationships")
    (output / "ontology.json").write_text(
        json.dumps(ontology.to_dict(), ensure_ascii=False, indent=2)
    )
    evidence, known = encode_evidence(ontology, raw)
    x = encode(torch.from_numpy(raw), torch.from_numpy(center), torch.from_numpy(scale))
    target = torch.as_tensor(data["y"], dtype=torch.float32)
    all_idx = np.arange(len(x))
    candidates = {}
    scores = pd.DataFrame(
        {k: data[k] for k in ("patient_id", "visit_id", "split", "y")}
    )
    diagnostics = []
    summary = {}
    for mode in args.modes:
        print(f"Training {mode} on {len(tr)} windows", flush=True)
        model, record = fit(mode, x, target, roles, evidence, known, ontology, args)
        torch.save(model.state_dict(), output / (mode + ".pt"))
        candidates[mode] = record
        p, z, c = infer(
            model, x, evidence, known, all_idx, args.batch_size, mode != "transformer"
        )
        scores[mode] = p
        if z is not None:
            diagnostics.extend(
                audit_decoding(mode, data["split"], evidence, known, c, ontology)
            )
        if mode == "fusion_ltn":
            # Window-level catalogues use max over bins with applicable evidence.
            any_known = known.any(dim=1).numpy()
            observed = evidence.max(dim=1).values.numpy()
            decoded = np.where(known.numpy(), c, 0.0).max(axis=1)
            np.savez_compressed(
                output / "embeddings.npz",
                ontology_embedding=z,
                concept_truth=observed,
                concept_known=any_known,
                concept_decoded=decoded,
                concept_names=np.array(ontology.names),
                **{k: data[k] for k in ("visit_id", "patient_id", "split", "y")},
            )
            supported = known[tr].any(dim=(1, 2)).numpy()
            if supported.sum() > 1:
                train_z = z[tr][supported]
                eigen = np.linalg.eigvalsh(np.cov(train_z, rowvar=False)).clip(min=0)
                proportions = eigen[eigen > 0] / max(eigen.sum(), 1e-30)
                summary = dict(
                    supported_training_windows=int(supported.sum()),
                    dimensions=LATENT_DIM,
                    mean_dimension_sd=float(train_z.std(axis=0).mean()),
                    effective_rank=(
                        float(np.exp(-np.sum(proportions * np.log(proportions))))
                        if proportions.size
                        else 0.0
                    ),
                )
    scores[scores.split.isin(["val", "test"])].to_csv(
        output / "predictions.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )
    pd.DataFrame(diagnostics).to_csv(output / "reasoning_audit.csv", index=False)
    with args.data.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    details = dict(
        arguments={
            key: value
            for key, value in vars(args).items()
            if key not in ("data", "output")
        },
        input_sha256=digest,
        models=candidates,
        embedding=summary,
        representation_reconstruction_weight=RECONSTRUCTION_WEIGHT,
        variance_weight=VARIANCE_WEIGHT,
        logic_weight=LOGIC_WEIGHT,
        versions=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            torch=str(torch.__version__),
        ),
    )
    (output / "training.json").write_text(json.dumps(details, indent=2, default=str))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--epochs", type=int, default=20)
    cli.add_argument("--patience", type=int, default=4)
    cli.add_argument("--batch-size", type=int, default=384)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--seed", type=int, default=42)
    cli.add_argument(
        "--modes",
        nargs="+",
        choices=MODES + AUXILIARY_MODES,
        default=["fusion_ltn"],
        help="Train OntoLT-Sepsis (fusion_ltn) or selected ablations.",
    )
    args = cli.parse_args()
    if len(set(args.modes)) != len(args.modes):
        cli.error("Specify each model mode only once")
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1:
        cli.error("Expected positive training budgets")
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        dir=args.output.parent, prefix="." + args.output.name + "-"
    ) as tmp:
        out = Path(tmp) / "run"
        out.mkdir()
        run(args, out)
        out.rename(args.output)


if __name__ == "__main__":
    main()
