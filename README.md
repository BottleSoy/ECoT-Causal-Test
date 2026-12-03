# When a Commitment Direction Is Not an Exploration Lever: A Cross-Model Audit — Companion Artifact

This repository is the standalone companion artifact for the paper *"When a Commitment Direction Is Not an Exploration Lever: A Cross-Model Audit"*. It provides the 24-question multipart seed dataset, full cross-model evaluation reports and per-question trajectory summaries, single-model behavioral control summaries, CPU-reproducible figure/table scripts, unit tests, and optional GPU re-execution scripts.

## Repository Structure

```text
.
├── data/
│   ├── LICENSE                                    # CC BY 4.0 license for data/
│   ├── seeds/
│   │   └── multipart_gen.json                     # 24-question multipart task family
│   ├── results/
│   │   ├── stage0_expanded_report_v2.json         # Primary crossfit/disjoint report (24q core, 12q sampling)
│   │   ├── stage0_report_v2.json                  # Four-cell calibration audit report (4q pilot)
│   │   ├── q1_single_model_result_summary.json    # Single-model urge, norm-control, and four-arm summary
│   │   └── q1_urge_b400_result_summary.json       # Single-model urge-vs-entropy reproduction (n=520, Appendix)
│   └── summaries/
│       ├── expanded_crossfit_disjoint.json        # Full 24q/23q 5-model summary with per-question series
│       ├── crossfit_disjoint.json                 # 4q pilot summary (crossfit / disjoint)
│       ├── crossfit_legacy_overlap.json           # 4q pilot summary (crossfit / legacy-overlap)
│       ├── legacy_disjoint.json                   # 4q pilot summary (legacy / disjoint)
│       └── legacy_legacy_overlap.json             # 4q pilot summary (legacy / legacy-overlap)
├── ecot/                                          # Shared statistical, provenance, record, and text-health library
├── engine/                                        # GPU evaluation/sampling and offline summary/report pipelines
├── scripts/                                       # Paper figure/table generators and CPU unit tests
├── manifests/
│   └── public_manifest.json                       # SHA-256 and byte-size manifest of all package files
├── LICENSE                                        # Apache License 2.0 (code)
├── NOTICE                                         # Attribution and third-party model scope
└── requirements.txt                               # Tested Python dependencies
```

## Data Inventory & Paper Mapping

| File | Contents | Paper Mapping |
|---|---|---|
| `data/seeds/multipart_gen.json` | 24 multipart math, logic, code, and science questions | Section 4 (Experimental Design) |
| `data/results/stage0_expanded_report_v2.json` | Question-level bootstrap CIs for `crossfit` / `disjoint` (`sp_ext`, joint `cut + hnorm`, sampling diversity, health) | Table 1, Figures 1 & 3 |
| `data/results/stage0_report_v2.json` | Four-cell (`legacy`/`crossfit` × `legacy-overlap`/`disjoint`) 4-question calibration matrix | Figure 2, Appendix Table 3 |
| `data/summaries/expanded_crossfit_disjoint.json` | Per-question point trajectories (`series`), `sp_rand`, and `sp_total` across all 5 models | Section 5.1, Appendix A |
| `data/summaries/*.json` | Per-model and cross-model summaries for each 4-question calibration cell | Section 5.2, Appendix B |
| `data/results/q1_single_model_result_summary.json` | Single-model urge correlation, norm controls, and four-arm behavioral trade-offs | Section 5.4, Appendix Table 4 |
| `data/results/q1_urge_b400_result_summary.json` | Single-model urge-vs-entropy reproduction (`n=520`, Pearson `-0.4387`, Spearman `-0.7395`) | Appendix C |

## CPU Quickstart

Install the CPU dependencies (`numpy`, `matplotlib`):

```bash
pip install numpy==2.5.3 matplotlib==3.10.7
```

### 1. Run Unit Tests

```bash
python scripts/test_q1x_core.py
python scripts/test_q1x_report.py
python scripts/test_paper_artifacts.py
```

### 2. Regenerate Paper Figures and LaTeX Tables

By default, outputs are written to `out/figures/` and `out/tables/` using exclusive creation (existing target files will not be overwritten):

```bash
python scripts/make_figures.py
python scripts/make_tables.py
```

To generate Chinese-header LaTeX tables:

```bash
python scripts/make_tables.py --language zh --output-dir out/tables_zh
```

Custom input/output paths are supported via `--canonical`, `--small-sample`, `--q1-summary`, and `--output-dir`.

## Optional GPU Re-Execution

Re-running model inference requires `torch`, `transformers`, `peft`, `safetensors`, and `accelerate` (see `requirements.txt`), along with local or HuggingFace access to the evaluated models (`Qwen3.5-4B-Base`, `Qwen3.5-4B`, `Qwen3.8-27B`, `gemma-4-12B-it`, `LFM2.5-24B-A2B`).

1. **Core trajectory evaluation** (leave-one-question-out or in-sample):

```bash
python engine/q1x_core2.py \
  --model qwen35_4b_base \
  --model-path <MODEL_PATH_OR_HF_ID> \
  --analysis crossfit \
  --te-partition disjoint \
  --probs data/seeds/multipart_gen.json \
  --n 24
```

2. **Continuation sampling under suppression**:

```bash
python engine/q1x_sample.py \
  --model qwen35_4b_base \
  --model-path <MODEL_PATH_OR_HF_ID> \
  --analysis crossfit \
  --te-partition disjoint \
  --probs data/seeds/multipart_gen.json \
  --n 12
```

3. **Offline cross-model summary and stage-0 bootstrap report**:

```bash
python engine/q1x_summary2.py --dir out/q1x2_crossfit/disjoint --json-out out/summary.json
python engine/q1x_report.py --input-root out --output out/stage0_report.json
```

## Licensing

- Source code and scripts: [Apache License 2.0](LICENSE)
- Data and result JSON files under `data/`: [CC BY 4.0](data/LICENSE)
- Third-party model weights and excluded auxiliary files: see [NOTICE](NOTICE)
