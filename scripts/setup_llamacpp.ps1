# Download official ggml-org/llama.cpp Windows CUDA 12.4 binaries strictly into G:\...\.tools\llama.cpp
# Compatible with Driver 591.86 (CUDA 13.1) on NVIDIA RTX 5070 (Blackwell).
param(
    [string]$Tag = "b13565"
)

. "$PSScriptRoot\env.ps1"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ToolsDir = Join-Path $ProjectRoot ".tools\llama.cpp"
$TmpDir   = Join-Path $ProjectRoot ".cache\tmp"
New-Item -ItemType Directory -Force -Path $ToolsDir, $TmpDir | Out-Null

$LlamaExe = Join-Path $ToolsDir "llama-server.exe"
if (Test-Path $LlamaExe) {
    Write-Host "[setup_llamacpp] llama-server.exe already installed at $LlamaExe"
    & $LlamaExe --version
    exit 0
}

$Assets = @(
    "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/llama-$Tag-bin-win-cuda-12.4-x64.zip",
    "https://github.com/ggml-org/llama.cpp/releases/download/$Tag/cudart-llama-bin-win-cuda-12.4-x64.zip"
)

foreach ($url in $Assets) {
    $fname = Split-Path $url -Leaf
    $zipPath = Join-Path $TmpDir $fname
    Write-Host "[setup_llamacpp] Downloading $fname into $TmpDir ..."
    curl.exe --http1.1 -L --fail --retry 3 --speed-limit 20000 --speed-time 15 -o $zipPath $url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $url" }
    Write-Host "[setup_llamacpp] Extracting $fname -> $ToolsDir ..."
    Expand-Archive -Path $zipPath -DestinationPath $ToolsDir -Force
    Remove-Item -Force $zipPath
}

Write-Host "[setup_llamacpp] Verifying llama-server.exe:"
& $LlamaExe --version
$cFree = [math]::Round((Get-PSDrive C).Free / 1GB, 3)
$gFree = [math]::Round((Get-PSDrive G).Free / 1GB, 2)
Write-Host "[setup_llamacpp] Done. Free space -> C: ${cFree} GB, G: ${gFree} GB"
