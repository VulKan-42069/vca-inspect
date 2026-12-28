# Full Staged Experiment Matrix for VCA-Inspect IEEE Paper (strictly Zero-C-Drive on G:)
# Run one stage at a time:
#   .\scripts\run_full_matrix.ps1 -Stage 1   # ConvNeXt-Tiny baseline (all datasets, clean + 4 degs)
#   .\scripts\run_full_matrix.ps1 -Stage 2   # Qwen3-VL-4B GGUF Q4_K_M (full RDD2022 + CODEBRIM)
#   .\scripts\run_full_matrix.ps1 -Stage 3   # RQ4 Dual-Backend (PyTorch BF16/NF4 vs GGUF Q4/Q8 & 8B)
#   .\scripts\run_full_matrix.ps1 -Stage 4   # Multi-Family (InternVL3.5-4B + Gemma 4 E4B)
param(
    [Parameter(Mandatory=$true)][ValidateSet(1,2,3,4)][int]$Stage
)

. "$PSScriptRoot\env.ps1"
$Py = ".\.venv\Scripts\python.exe"

switch ($Stage) {
    1 {
        Write-Host "=== STAGE 1: Supervised ConvNeXt-Tiny Baseline ==="
        & $Py scripts\run_cnn_baseline.py --dataset rdd2022
        & $Py scripts\run_cnn_baseline.py --dataset codebrim
    }
    2 {
        Write-Host "=== STAGE 2A: Qwen3-VL-4B GGUF Q4_K_M — Full RDD2022 Clean (cal + test_id + test_ood) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset rdd2022 --splits cal test_id test_ood `
            --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\qwen3vl4b_gguf_q4_rdd2022.jsonl"

        Write-Host "=== STAGE 2B: Qwen3-VL-4B GGUF Q4_K_M — RDD2022 Tropical Degradations (test_id) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset rdd2022 --splits test_id `
            --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations low_light:2 motion_blur:2 rain_haze:2 occlusion:2 --views all `
            --output "results\raw\qwen3vl4b_gguf_q4_rdd2022.jsonl"

        Write-Host "=== STAGE 2C: Qwen3-VL-4B GGUF Q4_K_M — Full CODEBRIM Clean (cal + test_id) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset codebrim --splits cal test_id `
            --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\qwen3vl4b_gguf_q4_codebrim.jsonl"

        Write-Host "=== STAGE 2D: Qwen3-VL-4B GGUF Q4_K_M — CODEBRIM Tropical Degradations (test_id) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset codebrim --splits test_id `
            --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations low_light:2 motion_blur:2 rain_haze:2 occlusion:2 --views all `
            --output "results\raw\qwen3vl4b_gguf_q4_codebrim.jsonl"
    }
    3 {
        Write-Host "=== STAGE 3A: Qwen3-VL-4B GGUF Q8_0 (Clean Full RDD2022 + CODEBRIM) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset rdd2022 --splits cal test_id test_ood `
            --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q8_0.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" --quantization gguf_q8_0 `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\qwen3vl4b_gguf_q8_rdd2022.jsonl"
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset codebrim --splits cal test_id `
            --model-path ".cache\gguf\Qwen3VL-4B-Instruct-Q8_0.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-4B-Instruct-GGUF" --quantization gguf_q8_0 `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\qwen3vl4b_gguf_q8_codebrim.jsonl"

        Write-Host "=== STAGE 3B: Qwen3-VL-8B GGUF Q4_K_M (Scale Study: 4B vs 8B) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset rdd2022 --splits cal test_id test_ood `
            --model-path ".cache\gguf\Qwen3VL-8B-Instruct-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-8B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-8B-Instruct-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\qwen3vl8b_gguf_q4_rdd2022.jsonl"
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset codebrim --splits cal test_id `
            --model-path ".cache\gguf\Qwen3VL-8B-Instruct-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-Qwen3VL-8B-Instruct-F16.gguf" `
            --model-id "Qwen/Qwen3-VL-8B-Instruct-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\qwen3vl8b_gguf_q4_codebrim.jsonl"

        Write-Host "=== STAGE 3C: PyTorch Transformers BF16 & NF4 (Dual-Backend Comparison) ==="
        foreach ($q in @("bf16", "nf4")) {
            & $Py scripts\run_benchmark.py `
                --dataset codebrim --splits cal test_id `
                --backend transformers --model-id "Qwen/Qwen3-VL-4B-Instruct" --quantization $q `
                --prompt-modes direct --degradations clean:0 --views all `
                --output "results\raw\qwen3vl4b_hf_${q}_codebrim.jsonl"
            & $Py scripts\run_benchmark.py `
                --dataset rdd2022 --splits cal test_id test_ood `
                --backend transformers --model-id "Qwen/Qwen3-VL-4B-Instruct" --quantization $q `
                --prompt-modes direct --degradations clean:0 --views all `
                --output "results\raw\qwen3vl4b_hf_${q}_rdd2022.jsonl"
        }
    }
    4 {
        Write-Host "=== STAGE 4A: InternVL3.5-4B GGUF Q4_K_M (InternViT Architecture) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset rdd2022 --splits cal test_id test_ood `
            --model-path ".cache\gguf\OpenGVLab_InternVL3_5-4B-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-OpenGVLab_InternVL3_5-4B-f16.gguf" `
            --model-id "OpenGVLab/InternVL3_5-4B-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\internvl35_4b_gguf_q4_rdd2022.jsonl"
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset codebrim --splits cal test_id `
            --model-path ".cache\gguf\OpenGVLab_InternVL3_5-4B-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\mmproj-OpenGVLab_InternVL3_5-4B-f16.gguf" `
            --model-id "OpenGVLab/InternVL3_5-4B-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\internvl35_4b_gguf_q4_codebrim.jsonl"

        Write-Host "=== STAGE 4B: Gemma 4 E4B GGUF Q4_K_M (Encoder-Free Unified Multimodal) ==="
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset rdd2022 --splits cal test_id test_ood `
            --model-path ".cache\gguf\gemma-4-E4B-it-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\gemma4-e4b-q4-mmproj-F16.gguf" `
            --model-id "google/gemma-4-E4B-it-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\gemma4_e4b_gguf_q4_rdd2022.jsonl"
        & $Py scripts\run_llamacpp_sweep.py `
            --dataset codebrim --splits cal test_id `
            --model-path ".cache\gguf\gemma-4-E4B-it-Q4_K_M.gguf" `
            --mmproj-path ".cache\gguf\gemma4-e4b-q4-mmproj-F16.gguf" `
            --model-id "google/gemma-4-E4B-it-GGUF" --quantization gguf_q4_k_m `
            --prompt-modes direct verbalized_coupled `
            --degradations clean:0 --views all `
            --output "results\raw\gemma4_e4b_gguf_q4_codebrim.jsonl"
    }
}
