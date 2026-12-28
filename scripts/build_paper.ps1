# Zero-C-Drive IEEE PDF builder using standalone Tectonic (21 MB, no MiKTeX/TeX Live install)
. "$PSScriptRoot\env.ps1"

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$ToolsDir = Join-Path $ProjectRoot ".tools\tectonic"
$TecCache = Join-Path $ProjectRoot ".cache\tectonic"
$TmpDir   = Join-Path $ProjectRoot ".cache\tmp"
New-Item -ItemType Directory -Force -Path $ToolsDir, $TecCache, $TmpDir | Out-Null

$TecExe = Join-Path $ToolsDir "tectonic.exe"
if (-not (Test-Path $TecExe)) {
    $url = "https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.17.0/tectonic-0.17.0-x86_64-pc-windows-msvc.zip"
    $zipPath = Join-Path $TmpDir "tectonic.zip"
    Write-Host "[build_paper] Downloading Tectonic 0.17.0 -> $ToolsDir ..."
    $ok = $false
    for ($i = 1; $i -le 5; $i++) {
        if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
        curl.exe --http1.1 -L --fail --speed-limit 20000 --speed-time 10 -o $zipPath $url
        if ($LASTEXITCODE -eq 0) { $ok = $true; break }
        Write-Host "[build_paper] Retry $i/5..."
    }
    if (-not $ok) { throw "Failed to download Tectonic" }
    Expand-Archive -Path $zipPath -DestinationPath $ToolsDir -Force
    Remove-Item -Force $zipPath
}

# Pin Tectonic's bundle cache strictly onto G: (scoped to this child process)
$origLocalAppData = $env:LOCALAPPDATA
try {
    $env:LOCALAPPDATA = $TecCache
    $env:XDG_CACHE_HOME = $TecCache
    Push-Location (Join-Path $ProjectRoot "paper")
    Write-Host "[build_paper] Compiling paper\main.tex -> paper\main.pdf ..."
    & $TecExe -X compile main.tex
    $rc = $LASTEXITCODE
    Pop-Location
    if ($rc -ne 0) { exit $rc }
} finally {
    $env:LOCALAPPDATA = $origLocalAppData
}

$cFree = [math]::Round((Get-PSDrive C).Free / 1GB, 3)
$gFree = [math]::Round((Get-PSDrive G).Free / 1GB, 2)
Write-Host "[build_paper] PDF ready: paper\main.pdf | Free space -> C: ${cFree} GB, G: ${gFree} GB"
