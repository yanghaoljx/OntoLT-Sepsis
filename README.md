# OntoLT-Sepsis

OntoLT-Sepsis is a PyTorch model for early sepsis risk prediction. It combines a temporal Transformer with evidence derived from a clinical ontology. A differentiable logic loss encourages consistency between individual findings and their co-occurrence within a time bin.

This repository contains model source code, six ontology modules, a random-input generator and tests. It includes no patient records, study results, fitted parameters or pretrained weights. The model is intended for research. It has no built-in clinical decision threshold.

## Quick start

Download and extract the source ZIP or clone this repository. Open a terminal in the directory containing `requirements.txt` and `early_sepsis/`. Use Python 3.11 or 3.12 in a fresh environment. The commands below use a CPU.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python -m early_sepsis.demo --output runs/random.npz
python -m early_sepsis.transformer_train --data runs/random.npz --output runs/demo --epochs 1
```

On Windows, activate the environment with `.venv\Scripts\activate`. Choose a new output path for each run. The demo creates random inputs locally with labels unrelated to the measurements. Use it to check installation and execution only.

## Predict and extract embeddings

Run this example from the same repository root after completing the quick start. Use only checkpoints from a trusted source.

```python
import numpy as np
from early_sepsis.transformer_model import FrozenTransformer

model = FrozenTransformer("runs/demo")
with np.load("runs/random.npz", allow_pickle=False) as data:
    x = data["X"][data["split"] == "test"]
    names = data["feature_names"].tolist()

risk = model.score(x, names)           # One probability per window
z = model.represent(x, names)          # One 16-dimensional vector per window
assert risk.shape == (len(x),)
assert z.shape == (len(x), 16)
```

## Prepare your own inputs

Use only data you are authorized to process. Prepare one NumPy `.npz` file per prediction horizon. Build each observation window using information available by the prediction cutoff. For a 6-hour lead time, end a positive window 6 hours before the defined event. Define comparable cutoffs for controls before fitting. The model does not derive labels or cutoffs from raw records.

| Array | Shape | Definition |
| --- | --- | --- |
| `X` | N × T × F | Floating-point measurements in raw units. Use chronological bins and NaN for missing values. |
| `feature_names` | F | Unique Unicode strings in column order. Include `age` in years in the last bin and at least one supported observation. |
| `y` | N | Binary labels, 0 or 1. |
| `split` | N | Unicode strings `train`, `val` and `test`. Training and validation each require both labels. |
| `patient_id` | N | Pseudonymous patient keys, integers or Unicode strings. |
| `visit_id` | N | Pseudonymous encounter keys, integers or Unicode strings. |

Keep each patient and encounter in a single split. Avoid object arrays. Use the same time bins, units and feature order for training and inference. The demo uses eight bins. Inspect the supported feature names and units with the following command.

```bash
python -c "from early_sepsis.clinical_ontology import read_catalogue; print({k: v['unit'] for k, v in read_catalogue()['channels'].items()})"
```

The ontology fits age-specific reference distributions on training windows only. A channel needs at least 30 observed training windows within an eligible age band and enough variation for a usable reference. Unsupported findings are masked. Without any supported channel, fitting stops.

## Model and training

- [Clinical ontology](ontology/early_warning) defines 64 observation channels, 13 finding domains and three co-occurrence patterns. [Grounding code](early_sepsis/clinical_ontology.py) converts measurements to continuous evidence scores and availability masks.
- [Model](early_sepsis/transformer_model.py) encodes scaled measurements and masks with a two-layer, four-head Transformer. An evidence encoder produces a 16-dimensional vector. A residual head fuses it with the temporal representation. With no supported evidence, the residual and vector are zero.
- [Training](early_sepsis/transformer_train.py) combines binary cross-entropy, masked reconstruction, an embedding variance penalty and masked logic constraints. Checkpoint selection uses validation average precision.

The default mode is `fusion_ltn` (OntoLT-Sepsis). For optional architectural ablations, supply one or more modes.

```bash
python -m early_sepsis.transformer_train --data data/windows.npz --output runs/model --modes transformer fusion fusion_ltn
```

| Mode | Architecture |
| --- | --- |
| `transformer` | Temporal backbone only |
| `fusion` | Backbone plus ontology representation without logic loss |
| `fusion_ltn` | OntoLT-Sepsis with representation fusion and logic loss |
| `concept_only` | Auxiliary finding reconstruction without representation fusion |
| `logic_only` | Auxiliary finding reconstruction and logic loss without representation fusion |

For inference, keep the selected checkpoint, `scaler.npz` and fitted `ontology.json` together. Training also writes local predictions, diagnostics, run metadata and, for the full model, window embeddings. These files can contain sensitive information. Keep all inputs and generated files private.

## License

[MIT](LICENSE). The license covers the software and accompanying ontology definitions. Obtain any clinical data separately under the applicable access conditions.
