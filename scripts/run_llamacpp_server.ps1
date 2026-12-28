# Launch local llama-server (CUDA 12.4) for VCA-Inspect GGUF vision experiments
# Example:
#   .\scripts\run_llamacpp_server.ps1 -ModelPath ".cache\gguf\Qwen3VL-4B-Instruct-Q4_K_M.gguf" -MmprojPath ".cache\gguf\mmproj-Qwen3VL-4B-Instruct-F16.gguf"
param(
    [Parameter(Mandatory=$true)][string]$ModelPath,
    [Parameter(Mandatory=$true)][string]$MmprojPath,
    [int]$Port = 8090,
    [int]$CtxSize = 4096,
    [int]$GpuLayers = 99
)

. "$PSScriptRoot\env.ps1"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$LlamaExe = Join-Path $ProjectRoot ".tools\llama.cpp\llama-server.exe"
if (-not (Test-Path $LlamaExe)) {
    throw "llama-server.exe not found at $LlamaExe. Run .\scripts\setup_llamacpp.ps1 first."
}

$ResolvedModel  = if ([System.IO.Path]::IsPathRooted($ModelPath))  { $ModelPath }  else { Join-Path $ProjectRoot $ModelPath }
$ResolvedMmproj = if ([System.IO.Path]::IsPathRooted($MmprojPath)) { $MmprojPath } else { Join-Path $ProjectRoot $MmprojPath }

Write-Host "[llama-server] Starting on http://127.0.0.1:$Port"
Write-Host "  Model : $ResolvedModel"
Write-Host "  Mmproj: $ResolvedMmproj"

& $LlamaExe `
    --model $ResolvedModel `
    --mmproj $ResolvedMmproj `
    --host 127.0.0.1 `
    --port $Port `
    --ctx-size $CtxSize `
    --n-gpu-layers $GpuLayers `
    --flash-attn on `
    --parallel 1
