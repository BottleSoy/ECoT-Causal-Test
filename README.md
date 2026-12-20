# Auditing Commitment Directions in Autoregressive Reasoning — Companion Artifact

This repository is the standalone companion artifact for the paper *"Auditing Commitment Directions in Autoregressive Reasoning: Marker Validity, Target Engagement, and Behavioral Outcomes"*. It provides:

1. The frozen **24-question multipart seed suite** (`data/seeds/multipart_gen.json`) and the **external English GSM8K seed set** (`data/seeds/gsm8k_test.json`, first 30 test questions evaluated for out-of-domain phenomenon replication; no L4 answer accuracy evaluation).
2. Complete cross-model marker, engagement, L2 lexical + L3 cross-family semantic diversity, matched-prefix four-arm direction control (576 single-step finite logit bound checks), full 24-question $2\times 2$ calibration matrices, external English GSM8K replication reports, and single-model four-arm behavioral trade-off summaries.
3. Pure-CPU figure/table generators and unit tests, plus optional GPU re-execution scripts.

## Repository Structure

```text
.
├── data/
│   ├── LICENSE                                        # CC BY 4.0 license for original data/
│   ├── seeds/
│   │   ├── multipart_gen.json                         # Frozen 24-question multipart suite
│   │   └── gsm8k_test.json                            # External English GSM8K test set (MIT; first 30/18 used)
│   ├── results/
│   │   ├── stage0_expanded_report_v2.json             # Primary LOQO/disjoint report (24q core, 12q sampling)
│   │   ├── stage0_report_v2.json                      # 4-question pilot 2x2 calibration report
│   │   ├── q1_single_model_result_summary.json        # Single-model urge, norm-control, and four-arm summary
│   │   ├── q1_norm_control_baseline.json              # Per-cut baseline & injection rows (Table III / Fig. 2a)
│   │   ├── q1_urge_b400_result_summary.json           # Single-model urge-vs-entropy reproduction (n=520)
│   │   ├── expA_l3_taxonomy.json                      # Cross-family L3 semantic dispersion & failure taxonomy (1,836 conts.)
│   │   ├── expA2_l3_extra.json                        # Cross-family L3 semantic dispersion for 4-arm controls & GSM8K
│   │   ├── expB_dir_control_qwen35_4b_base.json       # Matched-prefix 4-arm control & 288 Prop. 2(2) checks (4B-Base)
│   │   ├── expB_dir_control_qwen35_4b.json            # Matched-prefix 4-arm control & 288 Prop. 2(2) checks (4B-it)
│   │   ├── expC_gsm8k_summary.json                    # External GSM8K 3-model summary (Core N=30, Sample N=17-18)
│   │   └── expD_cal2x2_n24_<model>.json               # Full N=24 (119-pair) H100 2x2 calibration matrices (5 models)
│   └── summaries/
│       ├── expanded_crossfit_disjoint.json            # Full 24q/23q 5-model per-question trajectories (`series`)
│       ├── crossfit_*.json / legacy_*.json            # 4-question pilot calibration cell summaries
│       └── gsm8k/
│           ├── core_<model>.json                      # External GSM8K LOQO/disjoint per-question trajectories (3 models, N=30)
│           └── sample_<model>_result.json             # External GSM8K continuation suppression summaries (3 models, N=17-18)
├── ecot/                                              # Shared statistical, provenance, record, and text-health library
├── engine/                                            # GPU core, sampling, L3 audit, direction control, and 2x2 scripts
├── scripts/                                           # CPU figure/table generators (including all 7 TNNLS figures) & unit tests
├── manifests/
│   └── public_manifest.json                           # SHA-256 and byte-size manifest of all package files
├── LICENSE                                            # Apache License 2.0 (code)
├── NOTICE                                             # Attribution, GSM8K MIT notice, and model scope
└── requirements.txt                                   # Tested Python dependencies
```

## Data Inventory & Paper Mapping

| File(s) | Contents | Paper Mapping |
|---|---|---|
| `data/seeds/multipart_gen.json` | 24 multipart math, logic, algorithm, and science questions | Section V-C, Table IV |
| `data/seeds/gsm8k_test.json` | External public English GSM8K test prompts (first 30 Core / 18 Sample; phenomenon replication only) | Sections V-C, VI-D, Table VII, Fig. 7 |
| `data/results/stage0_expanded_report_v2.json` | Primary LOQO/disjoint bootstrap CIs (`sp_ext`, joint `cut + hnorm`, L2 sampling, target engagement) | Table V, Table VI, Figs. 2, 4, 6 |
| `data/results/expD_cal2x2_n24_*.json` | Full $N=24$ (119-pair) H100 $2\times 2$ calibration audit across all 5 models (including `sp_total` invariance) | Section VI-B, Fig. 5(b) |
| `data/results/expA_l3_taxonomy.json` & `expA2_l3_extra.json` | Independent cross-family (`gemma-4-12B-it`) L3 semantic cosine dispersion & deterministic failure-mode taxonomy | Sections VI-C, VI-D, Tables VI & VII, Figs. 6 & 7 |
| `data/results/expB_dir_control_*.json` | Matched-prefix four-arm direction control (`base`, `supp_vext`, equal-norm `supp_rand_norm`, `supp_vtotal`) & 576 single-step Prop. 2(2) logit-span checks | Section VI-D, Table VII, Fig. 7(a) |
| `data/results/expC_gsm8k_summary.json` & `data/summaries/gsm8k/*` | External English GSM8K replication across `Qwen3.5-4B-Base`, `Qwen3.5-4B (it)`, and `LFM2.5-24B-A2B` (90 core pairs / 13,198 cuts; 53 intervention pairs / 1,908 continuations) | Section VI-D, Table VII, Fig. 7(b)–(c) |
| `data/summaries/expanded_crossfit_disjoint.json` | Per-question point trajectories (`series`), `sp_rand`, `sp_total`, and exit behavior across all 5 models | Section VI-A, Figs. 3(b), 4(b), 5(a) |
| `data/results/q1_single_model_result_summary.json` & `q1_norm_control_baseline.json` | Matched-prefix selection-bias probe ($H$, Simpson concentration $\phi$) and single-model four-arm behavioral trade-offs | Sections V-B, VI-E, Tables III & VIII, Figs. 2(a), 3(a) |

## CPU Quickstart

Install the CPU dependencies (`numpy`, `matplotlib`):

```bash
pip install numpy matplotlib
```

### 1. Run Unit Tests

```bash
python scripts/test_q1x_core.py
python scripts/test_q1x_report.py
python scripts/test_paper_artifacts.py
```

### 2. Regenerate All Seven Paper Figures (Pure CPU)

```bash
python scripts/make_tnnls_figures.py --output-dir out/tnnls_figures
```

Legacy baseline figure/table scripts (`scripts/make_figures.py`, `scripts/make_tables.py`) are also retained for backward compatibility.

## Optional GPU Re-Execution

Re-running model inference requires `torch`, `transformers`, `safetensors`, and `accelerate` (see `requirements.txt`), plus local or HuggingFace access to the evaluated models (`Qwen3.5-4B-Base`, `Qwen3.5-4B`, `Qwen3.8-27B`, `gemma-4-12B-it`, `LFM2.5-24B-A2B`).

1. **Primary 24-question LOQO core & continuation suppression**:

```bash
python engine/q1x_core2.py \
  --model qwen35_4b_base --model-path <MODEL_PATH_OR_HF_ID> \
  --analysis crossfit --te-partition disjoint \
  --probs data/seeds/multipart_gen.json --n 24

python engine/q1x_sample.py \
  --model qwen35_4b_base --model-path <MODEL_PATH_OR_HF_ID> \
  --analysis crossfit --te-partition disjoint \
  --probs data/seeds/multipart_gen.json --n 12
```

2. **External English GSM8K phenomenon replication (30 core / 18 sample; no L4 accuracy)**:

```bash
python engine/q1x_core2.py \
  --model qwen35_4b_base --model-path <MODEL_PATH_OR_HF_ID> \
  --analysis crossfit --te-partition disjoint \
  --probs data/seeds/gsm8k_test.json --n 30 \
  --out out/gsm8k/core_qwen35_4b_base.json

python engine/q1x_sample.py \
  --model qwen35_4b_base --model-path <MODEL_PATH_OR_HF_ID> \
  --analysis crossfit --te-partition disjoint \
  --probs data/seeds/gsm8k_test.json --n 18 \
  --out out/gsm8k/sample_qwen35_4b_base
```

3. **Full $N=24$ $2\times 2$ calibration, matched-prefix four-arm direction control, and L3 semantic audit**:

```bash
python engine/expD_cal2x2_n24.py --model qwen35_4b_base --model-path <MODEL_PATH_OR_HF_ID>
python engine/expB_dir_control.py --model qwen35_4b_base --model-path <MODEL_PATH_OR_HF_ID>
python engine/expA_l3_taxonomy.py --encoder-path <GEMMA4_12B_PATH_OR_HF_ID>
python engine/expA2_l3_extra.py --encoder-path <GEMMA4_12B_PATH_OR_HF_ID>
```

## Licensing

- Source code and scripts: [Apache License 2.0](LICENSE)
- Original data and result JSON files under `data/`: [CC BY 4.0](data/LICENSE)
- External GSM8K test prompts (`data/seeds/gsm8k_test.json`): OpenAI GSM8K (MIT License); see [NOTICE](NOTICE)
- Third-party model weights and excluded auxiliary files: see [NOTICE](NOTICE)
