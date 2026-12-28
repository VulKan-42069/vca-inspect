# Preregistered Experimental Protocol: VCA-Inspect

Locked prior to running any VLM inference sweeps to guarantee clean train/calibration/test separation and prevent metric p-hacking.

## 1. Datasets & Exact Splits (Seed = 2026)
- **RDD2022 (Official Figshare Release, Arya et al. 2024, DOI `10.1002/gdj3.260`):**
  - Canonical 5-class Pascal VOC XML taxonomy: `D00` (Longitudinal Crack), `D10` (Transverse Crack), `D20` (Alligator Crack), `D40` (Pothole), `NO_DAMAGE`.
  - `cal` (300 images: Japan + India), `test_id` (500 images: Japan + India), `test_ood` (400 images: Czech + United_States), `train_ref` (300 images: Japan + India, used *only* for supervised ConvNeXt-Tiny baseline).
- **CODEBRIM (`h4tem/codebrim` / Zenodo DOI `10.5281/zenodo.2620292`):**
  - Canonical 6-class severity-ordered taxonomy: `ExposedBars > Spallation > Crack > CorrosionStain > Efflorescence > Background`.
  - `cal`: 100% of official CODEBRIM `val` split (616 images).
  - `test_id`: 100% of official CODEBRIM `test` split (632 images).
  - `train_ref`: 300 stratified images from official `train` (50/class, used *only* for supervised ConvNeXt-Tiny baseline).
  - Both **Strict Primary Severity** accuracy and **Any-Present-Defect** accuracy are logged, plus abstention rate stratified by `is_multi_defect`.

## 2. Tropical Field Degradation Suite
Deterministic per-image seeded perturbations at severity `s=2` (primary stress benchmark) and severity curve `s in {1, 2, 3}` (on primary model):
- `clean:0`, `low_light:2`, `motion_blur:2`, `rain_haze:2`, `occlusion:2`.

## 3. Models & Backends (RTX 5070 12 GB, Blackwell `sm_120`)
- **Primary 3 Compact VLM Families (Transformers):**
  1. `Qwen/Qwen3-VL-4B-Instruct` (BF16 + NF4)
  2. `OpenGVLab/InternVL3_5-4B-HF` (BF16 / NF4)
  3. `google/gemma-4-E4B-it` (NF4)
- **Scale & Runtime Comparison (RQ4):**
  - `Qwen/Qwen3-VL-4B-Instruct-GGUF` (`Q4_K_M`, `Q8_0` via `llama-server` CUDA)
  - `Qwen/Qwen3-VL-8B-Instruct-GGUF` (`Q4_K_M` via `llama-server` CUDA)
- **Supervised Vision Baseline:**
  - `convnext_tiny.fb_in22k_ft_in1k` fine-tuned on `train_ref`, temperature-scaled on `cal`.

## 4. Primary Metrics & Statistical Tests
- **Primary Selective Ranking Metric:** Excess AURC (**E-AURC**, lower is better) + Failure-Detection **AUROC** (following Traub et al., NeurIPS 2024).
- **Primary Risk-Controlled Metric:** **Coverage@Risk** ($\alpha \in \{0.05, 0.10, 0.15, 0.20\}$) calibrated with Clopper-Pearson UCB ($\delta = 0.10$) on `cal`, evaluated on held-out `test_id` / `test_ood` / degraded sets.
- **Calibration Metrics:** Equal-width ECE (15 bins), Adaptive ECE, Brier Score.
- **Uncertainty Significance:** 200-resample bootstrap 95% CIs + paired Wilcoxon signed-rank test (`VCA-Inspect` vs. each baseline scorer).
