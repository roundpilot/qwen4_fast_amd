# Builds the AMD executables into build\amd. Run from an x64 VS 2022 developer prompt; installs nothing.
param([string]$HipPath)
$ErrorActionPreference = 'Stop'

if (-not $HipPath) { $HipPath = $env:HIP_PATH }
if (-not $HipPath -or -not (Test-Path $HipPath)) { Write-Error 'HIP SDK not found.'; exit 1 }
$hip = (Resolve-Path $HipPath).Path
$clang = @("$hip\lib\llvm\bin\clang++.exe", "$hip\bin\clang++.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $clang) { Write-Error 'HIP SDK not found.'; exit 1 }

$root = (Resolve-Path "$PSScriptRoot\..\..").Path
$out = Join-Path $root 'build\amd'
New-Item -ItemType Directory -Force $out | Out-Null

$flags = '-x hip -O3 -fno-fast-math -ffp-contract=off -DQ4_AMD_HIP --offload-arch=gfx1100'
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
# rocBLAS needs its Tensile library beside the DLL; keep gfx1100 and the shared files only
$lib = "$hip\bin\rocblas\library"
if (-not (Test-Path $lib)) { Write-Error "Missing $lib"; exit 1 }
New-Item -ItemType Directory -Force "$out\rocblas\library" | Out-Null
Get-ChildItem $lib -File | Where-Object { $_.Name -notmatch 'gfx' -or $_.Name -match 'gfx1100' } |
    Copy-Item -Destination "$out\rocblas\library"
$blt = "$hip\bin\hipblaslt\library"
if (-not (Test-Path $blt)) { Write-Error "Missing $blt"; exit 1 }
New-Item -ItemType Directory -Force "$out\hipblaslt\library" | Out-Null
Get-ChildItem $blt -File | Where-Object { $_.Name -notmatch 'gfx' -or $_.Name -match 'gfx1100' } |
    Copy-Item -Destination "$out\hipblaslt\library"

$commit = (git -C $root rev-parse HEAD 2>$null)
"commit: $commit`nhip: $hip`nbuilt: $((Get-Date).ToUniversalTime().ToString('s'))Z" | Set-Content "$out\BUILD_INFO.txt"
Get-ChildItem $out -File -Exclude SHA256SUMS.txt | Get-FileHash -Algorithm SHA256 |
    ForEach-Object { "$($_.Hash.ToLower())  $(Split-Path $_.Path -Leaf)" } | Set-Content "$out\SHA256SUMS.txt"
Write-Host "Built into $out"
