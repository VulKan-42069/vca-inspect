# Zero-C-Drive Environment Guardrail for VCA-Inspect
# Dot-source this before running any uv, Python, Hugging Face, PyTorch, or llama.cpp command:
#   . .\scripts\env.ps1

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$CacheRoot = Join-Path $ProjectRoot ".cache"

$Dirs = @(
    "$CacheRoot\uv",
    "$CacheRoot\uv-python",
    "$CacheRoot\uv-tools",
    "$CacheRoot\pip",
    "$CacheRoot\hf",
    "$CacheRoot\hf\hub",
    "$CacheRoot\hf\datasets",
    "$CacheRoot\xdg",
    "$CacheRoot\torch",
    "$CacheRoot\triton",
    "$CacheRoot\cuda",
    "$CacheRoot\matplotlib",
    "$CacheRoot\tmp"
)
foreach ($d in $Dirs) {
    if (-not (Test-Path $d)) {
        New-Item -ItemType Directory -Force -Path $d | Out-Null
    }
}

$env:UV_CACHE_DIR          = "$CacheRoot\uv"
$env:UV_PYTHON_INSTALL_DIR = "$CacheRoot\uv-python"
$env:UV_TOOL_DIR           = "$CacheRoot\uv-tools"
$env:PIP_CACHE_DIR         = "$CacheRoot\pip"
$env:HF_HOME               = "$CacheRoot\hf"
$env:HF_HUB_CACHE          = "$CacheRoot\hf\hub"
$env:HF_DATASETS_CACHE     = "$CacheRoot\hf\datasets"
$env:XDG_CACHE_HOME        = "$CacheRoot\xdg"
$env:TORCH_HOME            = "$CacheRoot\torch"
$env:TRITON_CACHE_DIR      = "$CacheRoot\triton"
$env:CUDA_CACHE_PATH       = "$CacheRoot\cuda"
$env:MPLCONFIGDIR          = "$CacheRoot\matplotlib"
$env:TEMP                  = "$CacheRoot\tmp"
$env:TMP                   = "$CacheRoot\tmp"
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:HF_HUB_DISABLE_XET             = "1"
$env:PYTHONUTF8                     = "1"
$env:PYTHONUNBUFFERED               = "1"

# Guardrail check: confirm C: and G: free space
$cFree = [math]::Round((Get-PSDrive C).Free / 1GB, 2)
$gFree = [math]::Round((Get-PSDrive G).Free / 1GB, 2)
Write-Host "[env.ps1] All caches & TEMP locked to $CacheRoot | Free space -> C: ${cFree} GB, G: ${gFree} GB"
