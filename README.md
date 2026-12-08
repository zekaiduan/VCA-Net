# VCA-Net

VCA-Net assesses academic manuscripts against venue-specific requirements. This repository provides the ICLR implementation, training recipes, and evaluation entry points.

## Method

An Agent parses the call for papers (CFP) into structured requirements and extracts manuscript evidence. Document measurements support executable format checks. Confirmed blocking violations can trigger desk rejection.

SciBERT encodes text, requirements, and Agent features. ViT and TAPAS encode figures and tables. Constraint-manuscript cross-attention (CMCA) aligns each requirement with manuscript evidence. Venue-adaptive constraint aggregation (VACA) uses constraint weights and a venue prototype to aggregate this information. Residual fusion combines a content logit with a learned correction. Validation data determine the final threshold.

Training uses a larger collection of cached multimodal features for basic training, followed by a smaller subset with Agent features and training-only semantic supervision. Diagnostic reports present decisions, verified violations, constraint satisfaction, and evidence locations. An optional topic-screening branch is available in the system implementation.

## Repository structure

| Path | Purpose |
|---|---|
| `iclr/` | Archived main experiment, historical configurations, fusion refitting, and result replay |
| `system/` | Accompanying manuscript assessment, format checks, topic utilities, and diagnostic reports |
| `*/agent_parsing/`, `*/cfp_parsing/`, `*/manuscript_parsing/` | Structured Agent parsing and evidence validation |
| `*/pdf_parsing/`, `*/compliance/` | PDF extraction, document measurements, and rule evaluation |
| `*/encoders/`, `*/model/` | Multimodal encoding, CMCA, VACA, prototypes, and prediction |
| `*/train/`, `*/evaluation/` | Training, checkpoints, calibration, and metrics |
| `*/configs/` | Training recipes, encoder settings, and example input schemas |
| `bind_features.py` | Relocation of separately distributed feature manifests |
| `reference/` | ICLR checkpoints, frozen representations, split manifests, and archived results |
| `venue_assets/` | ICLR 2023-2025 CFP text, parsed constraints, and executable rule bindings |

Use `iclr/` for the archived main experiment and `system/` for the accompanying assessment tools. Match model configurations and preprocessing provenance to the selected checkpoint.

## Installation

Use Python 3.11 and a dedicated environment. From the repository root, run

```bash
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on Linux. Then install dependencies

```bash
python -m pip install -r iclr/requirements.txt
```

GPU execution requires a compatible PyTorch installation. Encoder configuration files specify SciBERT, ViT, and TAPAS model locations. For offline execution, provide local weights through `--encoder-config` and `--local-files-only`.

## Agent configuration

The backend is a deployed Qwen2.5-32B-Instruct-AWQ model exposed through an OpenAI-compatible API. Set the following environment variables in the terminal running the experiment

```text
LLM_BASE_URL=http://127.0.0.1:8000/v1
LLM_MODEL=Qwen2.5-32B-Instruct-AWQ
LLM_API_KEY=EMPTY
```

Use the actual served model ID. Supply the service key through the environment when authentication is enabled. The client connects to an existing model service.

## Inputs

Provide manuscript PDFs, the applicable CFP text, and labeled manifests. `iclr/configs/manifest.example.json` illustrates manuscript IDs, family IDs, venue, year, split, label, and source paths. Replace its placeholders with actual inputs. Keep manuscript families isolated across splits.

This release includes source code, configuration templates, ICLR checkpoints and frozen result-replay representations in `reference/`, and yearly CFP assets in `venue_assets/`. The selected final checkpoint is `reference/residual.pt`, with fusion threshold `0.6776889562606812`; `parent_final.pt` is the earlier parent model. The replay representations cover 181 training, 94 validation, and 292 test manuscripts. Raw PDFs, full per-manuscript feature caches, pretrained multimodal encoders, and Qwen weights are not included.

## Training workflow

Run the following commands from `iclr/`. Prepare the input manifests before execution.

```bash
python -m cli --help

python -m cli prepare --manifest /data/iclr/basic.json --out-dir /data/iclr/features/basic --manuscript-mode basic --device cuda

python -m cli prepare --manifest /data/iclr/agent_train.json --out-dir /data/iclr/features/agent_train --manuscript-mode agent --teacher --device cuda

python -m cli prepare --manifest /data/iclr/validation.json --out-dir /data/iclr/features/validation --manuscript-mode agent --device cuda

python -m cli prepare --manifest /data/iclr/test.json --out-dir /data/iclr/features/test --manuscript-mode agent --device cuda
```

Each stage produces `manifest.prepared.json`. Build a training cohort by combining the appropriate prepared training records with prepared validation records while retaining their `split` fields. Basic training masks manuscript Agent features. Fine-tuning requires a source-consistent subset of basic training and its compatible checkpoint.

```bash
python -m cli train --phase basic --manifest /data/iclr/basic.cohort.json --checkpoint /data/iclr/models/basic.pt --config configs/iclr_historical_basic.json --device cuda

python -m cli train --phase finetune --manifest /data/iclr/finetune.cohort.json --init-checkpoint /data/iclr/models/basic.pt --checkpoint /data/iclr/models/final.pt --config configs/iclr_historical_finetune.json --device cuda

python -m experiments.run_fusion_v4 --parent /data/iclr/models/final.pt --finetune /data/iclr/finetune.cohort.json --test /data/iclr/features/test/manifest.prepared.json --config configs/fusion_v4.json --out /data/iclr/runs/fusion --device cuda
```

The fusion experiment fits its variants on training data and selects the variant and threshold on validation data before test evaluation. Use a new output directory for each run.

## Inference and reports

The inference manifest uses `split=inference` and explicit manuscript and CFP paths. From `system/`, run

```bash
python -m cli infer --manifest /data/iclr/inference.json --checkpoint /data/iclr/models/calibrated.pt --out-dir /data/iclr/reports --device cuda
```

The convenience entry point `python system/assess_iclr.py --help`, run from the repository root, uses the included yearly ICLR assets and defaults to `reference/residual.pt`. It also supports optional topic diagnostics using the included reference bank; provide the matching topic encoder separately. Multimodal encoders and the deployed Qwen service are required for PDF assessment.

JSON results retain scores, gate decisions, and evidence locations. Markdown reports provide readable summaries, with Agent-assisted text generated through the configured service. Unknown checks require review. Attention locations guide inspection and do not establish a causal explanation for rejection.

## Archived result replay

Using the included ICLR reference artifacts, run from the repository root

```bash
python iclr/iclr_main.py replay --reference reference --out runs/iclr_replay
```

Acceptance is the positive class. Classification metrics cover final decisions, including desk rejections. AUC metrics use continuous neural scores for manuscripts with neural predictions. PR-curve area and average precision are recorded separately.

## Reproducibility

Save input hashes, family-level splits, preprocessing versions, encoder and Agent settings, checkpoints, and validation calibration. Historical experiments used available PDFs after removing explicit identity and publication-status cues. Some files may differ from their original submissions. The historical test cohort has been inspected during development, so subsequent comparisons on it are diagnostic.

## Citation and licensing

Use the author-confirmed publication record when citing the project. The repository owner will specify code and data licensing terms separately.
