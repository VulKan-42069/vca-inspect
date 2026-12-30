# VCA-Inspect: Calibrated Selective Prediction & Conformal Abstention for Compact Local VLMs in Civil Infrastructure Inspection

**Author:** Amir Hafizi Bin Musa (Universiti Teknologi MARA (UiTM), Malaysia)  
**Web:** https://yiorzhe.dev · **ORCID:** [`0009-0001-8174-054X`](https://orcid.org/0009-0001-8174-054X)  
**Manuscript Status:** Under peer review (*Journal of Information Technology in Construction — ITcon*). Unpublished manuscript PDFs and LaTeX sources are withheld from this repository during review and will be linked upon publication.

---

## Overview

**VCA-Inspect** (*Visual-Consistency-Aware Conformal Abstention for Inspection*) is a training-free selective prediction framework for locally hosted 4B–8B Vision-Language Models (VLMs) on consumer GPUs. It adaptively fuses exact option-token logit entropy with 5-view geometric/photometric visual consistency (`VCA-Vis`: original, 90% center crop, gamma brightening, gamma darkening, and mild Gaussian blur) via empirical rank-CDF calibration on a strictly disjoint tuning subset ($\mathcal{D}_{\text{tune}}$), paired with a Bonferroni-adjusted Clopper–Pearson split conformal gate calibrated on an independent calibration subset ($\mathcal{D}_{\text{conf}}$) providing finite-sample selective risk control.

Evaluated across **168,296 local inferences** on a single **12 GB NVIDIA GeForce RTX 5070** spanning **RDD2022** (in-domain + cross-region shift), **CODEBRIM** (official validation & test splits), four synthetic tropical field degradations, three compact VLM families (`Qwen3-VL`, `InternVL3.5`, `Gemma-4`), both **PyTorch/Transformers** (`BF16`, `NF4`) and **`llama.cpp` GGUF** (`Q8_0`, `Q4_K_M`) backends, and a supervised `ConvNeXt-Tiny` reference.

## Key Headline Results (CODEBRIM `test_id`, $N=632$, Disjoint $N_{\text{tune}}=205 / N_{\text{conf}}=411$, $\alpha=0.15, \delta=0.10$)

| Model / Backend | 6-Cls Acc | Bin Acc | Bin E-AURC ↓ | Bin Cov@15% (Risk) | VCA Latency | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|
| ConvNeXt-Tiny (Supervised) | 79.6% | 94.1% | 0.0054 | 100.0% (5.9%) | 6 ms | 0.5 GB |
| Qwen3-VL-4B (HF BF16) | 53.6% | 81.6% | 0.0374 | 86.7% (12.2%) | 871 ms | 8.7 GB |
| Qwen3-VL-4B (HF NF4) | 47.8% | 82.1% | **0.0363** | 88.0% (12.1%) | 1,107 ms | **3.1 GB** |
| Qwen3-VL-4B (GGUF Q8\_0) | **53.8%** | 81.0% | 0.0366 | 82.4% (10.6%) | **661 ms** | 6.0 GB |
| Qwen3-VL-4B (GGUF Q4\_K\_M) | 52.2% | 80.1% | 0.0384 | 86.2% (12.7%) | 1,191 ms | 4.5 GB |
| Qwen3-VL-8B (GGUF Q4\_K\_M) | 48.4% | 84.5% | 0.0479 | 90.0% (13.0%) | 951 ms | 6.9 GB |
| InternVL3.5-4B (GGUF Q4\_K\_M) | 26.7% | 76.1% | 0.0391 | 73.3% (9.1%) | 1,728 ms | 3.8 GB |
| Gemma-4-E4B (GGUF Q4\_K\_M) | 42.2% | **84.8%** | 0.0410 | **91.1%** (12.2%) | 691 ms | 4.3 GB |

## Repository Layout

- `src/vca_inspect/` — Core Python library (`schemas.py`, `datasets.py`, `degradations.py`, `runners.py`, `uncertainty.py`, `conformal.py`, `baseline_cnn.py`, `paper_metrics.py`, `analysis.py`, `env_guard.py`).
- `scripts/` — Reproducible CLI scripts for dataset staging, PyTorch & `llama.cpp` inference sweeps, supervised `ConvNeXt-Tiny` baseline training/evaluation, and metric/figure regeneration.
- `data/manifests/` — Deterministic, SHA-256 checksum-verified split manifests for RDD2022 (`1,382` images) and CODEBRIM (`1,548` crops).
- `results/tables/` — Complete aggregated evaluation artifacts (`master_results.json`, `itcon_journal_extras.json`, `convnext_baseline_summary.json`, `convnext_codebrim_clean_summary.json`) including paired bootstrap CIs and two-sided $p$-values, per-defect-class safety diagnostics, multi-label CODEBRIM metrics, and entropy-gated cascade ablations.
- `docs/protocol.md` — Preregistered experimental protocol.
- `tests/` — Unit tests (`tests/test_core.py`) verifying disjoint tuning/calibration conformal FWER guarantees, exact tie-broken E-AURC, paired bootstrap tests, and output parsing.

## Quick Reproduction

```powershell
# 1. Pin all caches locally and install environment
. .\scripts\env.ps1
uv sync --python 3.11

# 2. Run unit tests
.\.venv\Scripts\python.exe tests\test_core.py

# 3. Fetch public RDD2022 & CODEBRIM splits matching data/manifests/
.\.venv\Scripts\python.exe scripts\prepare_datasets.py

# 4. Run benchmarks (PyTorch / llama.cpp / ConvNeXt-Tiny) & rebuild result tables/figures
.\.venv\Scripts\python.exe scripts\run_cnn_baseline.py
.\.venv\Scripts\python.exe scripts\build_paper_assets.py
.\.venv\Scripts\python.exe scripts\build_itcon_assets.py
```

## License

This codebase is released under the [MIT License](LICENSE).

## Citation

```bibtex
@article{musa2026vcainspect,
  author  = {Musa, Amir Hafizi Bin},
  title   = {When Should a Local {VLM} Escalate to an Engineer? Calibrated Selective Prediction and Conformal Abstention for Compact Vision-Language Models in Civil Infrastructure Inspection},
  year    = {2026},
  note    = {Manuscript under review},
  url     = {https://github.com/VulKan-42069/vca-inspect}
}
```
