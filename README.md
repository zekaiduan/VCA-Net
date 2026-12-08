# VCA-Net: Agent-Driven Assessment of Academic Manuscripts with Venue-Specific Constraints

Official implementation of **VCA-Net** for ICLR manuscript assessment. This repository provides source code, training configurations, and evaluation entry points.

<p align="center">
  <img src="figures/pipeline_method.png" width="100%" alt="VCA-Net architecture with format screening, multimodal encoding, CMCA, VACA, residual prediction, topic diagnostics, and reporting">
</p>

The pipeline combines verified format screening, Agent-assisted multimodal encoding, CMCA evidence alignment, VACA aggregation, and residual acceptance prediction. The topic branch compares manuscript abstracts with an accepted-paper reference bank. In the current assessment entry point, it adds diagnostic information without applying a topic veto.

<details>
<summary><strong>Abstract</strong></summary>

VCA-Net assesses academic manuscripts using venue-specific requirements and multimodal evidence. An Agent extracts CFP requirements and manuscript features, while executable rules screen for confirmed blocking violations. SciBERT, ViT, and TAPAS encode text, figures, and tables. CMCA aligns requirements with evidence, and VACA aggregates the aligned information using a venue prototype. Residual fusion produces acceptance scores with validation-calibrated thresholds. Training combines larger-scale basic training with smaller-scale Agent-feature fine-tuning. Diagnostic reports retain decisions, constraint satisfaction, and evidence locations, with optional topic diagnostics and Agent-assisted narration.

</details>

## Highlights

- **Agent-assisted parsing** extracts structured venue requirements and manuscript evidence using a deployed Qwen2.5-32B-Instruct-AWQ service.
- **Multimodal evidence** combines SciBERT text features, ViT figure features, and TAPAS table features.
- **CMCA and VACA** align requirements with manuscript evidence and aggregate the resulting signals using venue-specific information.
- **Format screening** rejects manuscripts when supported evidence confirms a blocking violation. Unknown checks remain available for review.
- **Diagnostic reporting** preserves scores, verified violations, evidence locations, and available topic diagnostics.

## Data and model artifacts

The following ICLR artifacts are included in this repository.

| Resource | Repository path | Purpose |
|---|---|---|
| Final calibrated model | `reference/residual.pt` | Acceptance prediction with residual fusion |
| Parent model | `reference/parent_final.pt` | Model before residual fusion refitting |
| Frozen manuscript representations | `reference/train.representations.pt`, `reference/validation.representations.pt`, `reference/test.representations.pt` | Fusion refitting and archived result replay |
| Historical split manifests | `reference/basic.cohort.json`, `reference/finetune.cohort.json`, `reference/test.cohort.json` | Manuscript identities, splits, and labels |
| Experiment configuration and selection | `reference/protocol.json`, `reference/frozen_selection.json` | Training settings, validation selection, and thresholds |
| Archived metrics and predictions | `reference/summary.json`, `reference/residual.test.predictions.json`, `reference/residual.validation.predictions.json` | Aggregate results and per-manuscript predictions |
| Topic diagnostics | `reference/topic/` | Accepted-paper reference vectors and topic configuration |
| ICLR 2023-2025 CFP and rules | `venue_assets/cfp/`, `venue_assets/constraints/`, `venue_assets/rules/` | Year-specific requirements and executable checks |

The final model uses a validation-calibrated fusion threshold of `0.6776889562606812`. Frozen representations cover 181 training, 94 validation, and 292 test manuscripts. These representations support fusion refitting and result replay. Classification results cover 299 ICLR 2025 test manuscripts, including 7 desk rejections; ranking results cover the 292 manuscripts with neural scores. Split manifests identify the historical cohorts and do not indicate that every listed manuscript has a frozen representation.

## Repository structure

| Path | Purpose |
|---|---|
| `iclr/` | Archived main experiment, historical configurations, fusion refitting, and replay |
| `system/` | Accompanying assessment tools, format checks, topic diagnostics, and reporting |
| `*/agent_parsing/`, `*/cfp_parsing/`, `*/manuscript_parsing/` | Structured Agent parsing and evidence validation |
| `*/pdf_parsing/`, `*/compliance/` | PDF extraction, document measurements, and rule evaluation |
| `*/encoders/`, `*/model/` | Multimodal encoding, CMCA, VACA, prototypes, and prediction |
| `*/train/`, `*/evaluation/` | Training, checkpoints, calibration, and metrics |
| `*/configs/` | Training recipes, encoder settings, and input examples |
| `figures/pipeline_method.png` | Architecture overview |
| `reference/` | ICLR checkpoints, frozen representations, manifests, and archived results |
| `venue_assets/` | ICLR CFP text, parsed constraints, and rule bindings |
| `bind_features.py` | Relocation of separately distributed feature manifests |

Use `iclr/` for the archived main experiment and `system/` for the accompanying assessment tools. Match the model configuration, encoder settings, and preprocessing provenance to the selected checkpoint.

## Installation

Clone the repository and create an environment with Python 3.11 or 3.12.

```bash
git clone https://github.com/zekaiduan/VCA-Net.git
cd VCA-Net
python -m venv .venv
```

Activate the environment on Linux:

```bash
source .venv/bin/activate
```

Or activate it in Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies after activation:

```bash
python -m pip install -r iclr/requirements.txt
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

For GPU execution, install a PyTorch build compatible with your NVIDIA driver and CUDA environment. Encoder configurations specify the SciBERT, ViT, and TAPAS model locations. Offline execution requires local model weights and the `--encoder-config` and `--local-files-only` options.

The local CPU replay environment checked for this documentation uses Python 3.12.16, PyTorch 2.14.1+cpu, and Transformers 4.57.6. Qwen is deployed separately in its own server environment.

## Agent configuration

Start the deployed Qwen2.5-32B-Instruct-AWQ service before requesting Agent parsing or narration. Its endpoint must support the OpenAI-compatible API. On Linux, configure the client with:

```bash
export LLM_BASE_URL="http://127.0.0.1:8000/v1"
export LLM_MODEL="Qwen2.5-32B-Instruct-AWQ"
export LLM_API_KEY="EMPTY"
```

In Windows PowerShell, use:

```powershell
$env:LLM_BASE_URL = "http://127.0.0.1:8000/v1"
$env:LLM_MODEL = "Qwen2.5-32B-Instruct-AWQ"
$env:LLM_API_KEY = "EMPTY"
```

Replace the endpoint and served model ID with your deployment settings. Supply the actual service key through the environment if authentication is enabled. `127.0.0.1` assumes that the client can reach the server on the same machine or through an existing local tunnel.

## Input preparation

Provide manuscript PDFs, the applicable CFP text, and labeled manifests. `iclr/configs/manifest.example.json` illustrates the required fields. Replace its placeholders with actual paths and IDs. Manuscript versions from the same family must remain in one split.

| Field | Meaning |
|---|---|
| `paper_id` | Unique manuscript ID |
| `family_id` | Shared identity for versions or derivatives of one manuscript |
| `venue`, `year` | Target venue and applicable submission year |
| `split` | `train`, `validation`, `test`, or `inference` |
| `label` | Historical acceptance label for supervised records |
| `manuscript_path` | PDF path |
| `cfp_path` | Applicable CFP text |
| `cfp_cache`, `rule_specs` | Optional frozen constraints and executable rule bindings |

The commands below assume a Linux/AutoDL environment and use `/data/iclr/` as an example data root. Replace it with your actual directory. Use the same encoder configuration across preparation, training, and inference.

## Training workflow

### Prepare cached features

From the repository root, enter `iclr/` and run:

```bash
cd iclr
python -m cli --help

python -m cli prepare --manifest /data/iclr/basic.json --out-dir /data/iclr/features/basic --manuscript-mode basic --device cuda

python -m cli prepare --manifest /data/iclr/agent_train.json --out-dir /data/iclr/features/agent_train --manuscript-mode agent --teacher --device cuda

python -m cli prepare --manifest /data/iclr/validation.json --out-dir /data/iclr/features/validation --manuscript-mode agent --device cuda

python -m cli prepare --manifest /data/iclr/test.json --out-dir /data/iclr/features/test --manuscript-mode agent --device cuda
```

Each stage writes `manifest.prepared.json`. Teacher supervision is requested only for Agent training records. The fine-tuning training subset must match identities and sources in the basic-training set.

### Build training cohort manifests

The following Bash command creates the cohort files used below. Prepared manifests use resolved cache paths. Basic training uses the basic training records. Fine-tuning combines its training records and the held-out validation records, retaining their `split` fields.

```bash
python - <<'PY'
import json
from pathlib import Path

root = Path('/data/iclr')
def load(stage):
    path = root / 'features' / stage / 'manifest.prepared.json'
    return json.loads(path.read_text(encoding='utf-8'))

basic = load('basic')
fine = load('agent_train') + load('validation')
assert all(row['split'] == 'train' for row in basic)
assert {row['split'] for row in fine} == {'train', 'validation'}
for name, rows in [('basic', basic), ('finetune', fine)]:
    destination = root / (name + '.cohort.json')
    if destination.exists():
        raise FileExistsError(destination)
    destination.write_text(json.dumps(rows, indent=2), encoding='utf-8')
PY
```

### Train and calibrate

Continue from `iclr/`:

```bash
python -m cli train --phase basic --manifest /data/iclr/basic.cohort.json --checkpoint /data/iclr/models/basic.pt --config configs/iclr_historical_basic.json --device cuda

python -m cli train --phase finetune --manifest /data/iclr/finetune.cohort.json --init-checkpoint /data/iclr/models/basic.pt --checkpoint /data/iclr/models/final.pt --config configs/iclr_historical_finetune.json --device cuda

python -m experiments.run_fusion_v4 --parent /data/iclr/models/final.pt --finetune /data/iclr/finetune.cohort.json --test /data/iclr/features/test/manifest.prepared.json --config configs/fusion_v4.json --out /data/iclr/runs/fusion --device cuda
```

The archived temporal protocol uses 2023–2024 training/validation records and 2025 test records. Basic training masks manuscript Agent features and uses a fixed epoch budget. Fine-tuning uses validation data for checkpoint selection and calibration. The fusion experiment fits variants on training data and selects the variant and threshold using validation data before test evaluation. Use a new output directory for every experiment.

## Inference and reports

Use the included final checkpoint `reference/residual.pt`. From `iclr/`, return to the repository root and enter `system/`:

```bash
cd ..
cd system
python -m cli infer --manifest /data/iclr/inference.json --checkpoint ../reference/residual.pt --out-dir /data/iclr/reports --device cuda
```

The inference manifest uses `split=inference` and explicit manuscript and CFP paths. Typical outputs are:

```text
reports/
├── paper_id.report.json
└── paper_id.report.md
```

The general `cli infer` workflow runs format screening, neural prediction, and reporting. Topic diagnostics use the separate `system/assess_iclr.py` entry point, with `--topic-abstract`, `--topic-encoder`, and the corresponding `--topic-head` assets. The corresponding yearly assets are included under `venue_assets/`, and the topic configuration and reference vectors are included under `reference/topic/`. Inspect its options from the repository root with `python system/assess_iclr.py --help`.

**Current topic policy.** The packaged single-manuscript entry point evaluates topic similarity with `active=False`. It reports topic risk without changing the acceptance decision. A historical experiment that explicitly enabled topic veto uses a different decision policy. Include the policy when reporting results.

JSON results retain scores, gate decisions, constraint satisfaction, and evidence locations. Markdown reports provide readable summaries. Agent-assisted narration uses the configured model service. Unknown checks require further review. Attention locations guide inspection and do not establish a causal explanation for rejection.

## Archived result replay

Use the included reference files and run from the repository root:

```bash
python iclr/iclr_main.py replay --reference reference --out runs/iclr_replay
```

This workflow recomputes decisions from archived representations and checkpoints. Acceptance is the positive class. Classification metrics include desk rejections. Ranking metrics use continuous neural scores for manuscripts that reach neural prediction. PR-curve area and average precision are recorded separately. The historical cohort contains 299 classified manuscripts and 292 manuscripts with neural scores.

## Troubleshooting

| Symptom | Check |
|---|---|
| Model service cannot be reached | Confirm that Qwen is running and that the endpoint and served model ID match |
| Checkpoint or venue path cannot be found | Run from the documented directory and check the paths under `reference/` and `venue_assets/` |
| Missing `*.cohort.json` | Complete the cohort-manifest step after feature preparation |
| Cache/model provenance mismatch | Use matching preprocessing, encoder settings, and source identities |
| CUDA out of memory | Inspect GPU processes and release unused services before training |
| An `unknown` rule result | Inspect the evidence and applicability before drawing a compliance conclusion |

## Reproducibility

Save input hashes, family-level splits, preprocessing versions, encoder and Agent settings, checkpoints, and validation calibration. Historical experiments used available PDFs with explicit identity and publication-status cues removed. Some documents may differ from their original submission versions. The historical test cohort has been inspected during development, so subsequent comparisons on that cohort are diagnostic.

## Acknowledgement

The implementation uses [SciBERT](https://github.com/allenai/scibert), [ViT](https://github.com/google-research/vision_transformer), [TAPAS](https://github.com/google-research/tapas), and [Hugging Face Transformers](https://github.com/huggingface/transformers). The Agent backend is accessed through an OpenAI-compatible API.

## Citation and licensing

Citation details will be added when the author-confirmed publication record is available. The repository owner will specify code and data licensing terms separately.
