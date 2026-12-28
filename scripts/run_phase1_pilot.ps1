# Phase 1 Pilot Runner for VCA-Inspect (strictly Zero-C-Drive on G:)
# Runs a fast, statistically meaningful pilot across RDD2022 + CODEBRIM:
#   1. Qwen3-VL-4B GGUF (Q4_K_M via llama.cpp CUDA) - clean + tropical degradations + RQ1 elicitation
#   2. ConvNeXt-Tiny + Temperature Scaling supervised baseline (trained on train_ref only)
#   3. Generates Risk-Coverage curves, JSON summaries, and Markdown comparison report.
param(
    [int]$MaxSamplesPerSplit = 100
)

. "$PSScriptRoot\env.ps1"
$Py = ".\.venv\Scripts\python.exe"

Write-Host "=== [1/4] Qwen3-VL-4B GGUF Pilot on RDD2022 (cal + test_id + test_ood) ==="
& $Py scripts\run_llamacpp_sweep.py `
    --dataset rdd2022 `
    --splits cal test_id test_ood `
    --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" `
    --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
    --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" `
    --quantization gguf_q4_k_m `
    --prompt-modes direct verbalized_coupled `
    --degradations clean:0 low_light:2 motion_blur:2 rain_haze:2 occlusion:2 `
    --views all `
    --max-samples $MaxSamplesPerSplit `
    --output "results\raw\pilot_qwen3vl4b_gguf_q4_rdd2022.jsonl"

Write-Host "=== [2/4] Qwen3-VL-4B GGUF Pilot on CODEBRIM (cal + test_id) ==="
& $Py scripts\run_llamacpp_sweep.py `
    --dataset codebrim `
    --splits cal test_id `
    --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" `
    --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
    --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" `
    --quantization gguf_q4_k_m `
    --prompt-modes direct verbalized_coupled `
    --degradations clean:0 low_light:2 motion_blur:2 rain_haze:2 occlusion:2 `
    --views all `
    --max-samples $MaxSamplesPerSplit `
    --output "results\raw\pilot_qwen3vl4b_gguf_q4_codebrim.jsonl"

Write-Host "=== [3/4] ConvNeXt-Tiny Supervised Baseline (RDD2022 + CODEBRIM) ==="
& $Py scripts\run_cnn_baseline.py --dataset rdd2022
& $Py scripts\run_cnn_baseline.py --dataset codebrim

Write-Host "=== [4/4] Generating Pilot Report & Figures ==="
& $Py scripts\run_pilot_report.py `
    --dataset rdd2022 --test-split test_id --test-deg clean:0 `
    --jsonl "results\raw\pilot_qwen3vl4b_gguf_q4_rdd2022.jsonl" "results\raw\convnext_tiny_rdd2022.jsonl"
& $Py scripts\run_pilot_report.py `
    --dataset codebrim --test-split test_id --test-deg clean:0 `
    --jsonl "results\raw\pilot_qwen3vl4b_gguf_q4_codebrim.jsonl" "results\raw\convnext_tiny_codebrim.jsonl"
