# Builds the AMD executables into build\amd. Run from an x64 VS 2022 developer prompt; installs nothing.
param([string]$HipPath, [string]$BuildNote, [string]$Probes)
$ErrorActionPreference = 'Stop'

if (-not $HipPath) { $HipPath = $env:HIP_PATH }
if (-not $HipPath -or -not (Test-Path $HipPath)) { Write-Error 'HIP SDK not found.'; exit 1 }
$hip = (Resolve-Path $HipPath).Path
$clang = @("$hip\lib\llvm\bin\clang++.exe", "$hip\bin\clang++.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $clang) { Write-Error 'HIP SDK not found.'; exit 1 }

$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$out = Join-Path $root 'build\amd'
if (Test-Path $out) { Remove-Item $out -Recurse -Force }
New-Item -ItemType Directory -Force $out | Out-Null

$flags = '-x hip -O3 -fno-fast-math -ffp-contract=off -DQ4_AMD_HIP --offload-arch=gfx1100 -fhip-fp32-correctly-rounded-divide-sqrt'
$hipArgs = ($flags -split ' ') + @('-std=c++17', "-I$root\csrc", "-I$hip\include", '-Werror=ignored-attributes')
$libs = @('-x', 'none', "-L$hip\lib", '-lamdhip64')

function Invoke-Clang([string[]]$ClangArgs) {
    & $clang @ClangArgs
    if ($LASTEXITCODE -ne 0) { Write-Error "Build failed: $($ClangArgs[-1])"; exit 1 }
}

Invoke-Clang ($hipArgs + @("$root\csrc\engine_iq.cu") + $libs + @('-lrocblas', '-o', "$out\qwen4_fast_amd.exe"))
Invoke-Clang ($hipArgs + @("$root\csrc\amd\selftest_amd.cpp") + $libs + @('-o', "$out\selftest_amd.exe"))
Invoke-Clang @('-std=c++17', '-O2', "-I$root\csrc", "$root\tests\test_gguf_trunk.cpp", '-o', "$out\test_gguf_trunk.exe")

foreach ($pat in 'amdhip64_7.dll', 'amd_comgr*.dll', 'rocblas.dll', 'libhipblaslt.dll') {
    $f = Get-ChildItem "$hip\bin" -Filter $pat | Select-Object -First 1
    if (-not $f) { Write-Error "Missing $pat in $hip\bin"; exit 1 }
    Copy-Item $f.FullName $out
}
# Tensile libraries sit beside the DLLs; keep gfx1100 and the shared files only
foreach ($name in 'rocblas', 'hipblaslt') {
    $src = "$hip\bin\$name\library"
    if (-not (Test-Path $src)) { Write-Error "Missing $src"; exit 1 }
    New-Item -ItemType Directory -Force "$out\$name\library" | Out-Null
    Get-ChildItem $src -File | Where-Object { $_.Name -notmatch 'gfx' -or $_.Name -match 'gfx1100' } |
        Copy-Item -Destination "$out\$name\library"
    if (-not (Get-ChildItem "$out\$name\library" -File -Filter '*gfx1100*')) { Write-Error "No gfx1100 files in $name library"; exit 1 }
}

# CI passes the probe report so the checksum list covers it; a home build has none
if ($Probes) {
    if (-not (Test-Path $Probes)) { Write-Error "Probe report not found: $Probes"; exit 1 }
    Copy-Item $Probes "$out\probes.json"
}

$commit = 'unknown'
if (Get-Command git -ErrorAction SilentlyContinue) {
    try { $c = git -C $root rev-parse HEAD 2>$null; if ($LASTEXITCODE -eq 0 -and $c) { $commit = "$c".Trim() } } catch {}
    $global:LASTEXITCODE = 0  # a non-checkout leaves 128
}
"commit: $commit`
hip: $hip`
built: $((Get-Date).ToUniversalTime().ToString('s'))Z" | Set-Content "$out\BUILD_INFO.txt"
if ($BuildNote) { Add-Content "$out\BUILD_INFO.txt" $BuildNote }
$base = (Resolve-Path $out).Path.TrimEnd('\') + '\'
Get-ChildItem $out -File -Recurse | Where-Object { $_.Name -ne 'SHA256SUMS.txt' } | Sort-Object FullName | Get-FileHash -Algorithm SHA256 |
    ForEach-Object { "$($_.Hash.ToLower())  $($_.Path.Substring($base.Length).Replace('\', '/'))" } | Set-Content "$out\SHA256SUMS.txt"
Write-Host "Built into $out"
exit 0
