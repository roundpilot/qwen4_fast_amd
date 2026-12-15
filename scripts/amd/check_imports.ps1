# Fails when a binary in the folder imports a DLL found neither beside it nor in System32; needs dumpbin on PATH.
param([Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference = 'Stop'

# Installed by the AMD display driver into System32, absent on the runner; none are direct imports today (checked with a PE import parse of amdhip64_7.dll, rocblas.dll, libhipblaslt.dll, amd_comgr0702.dll).
$driverDlls = @()

$files = @(Get-ChildItem $Dir -File -ErrorAction SilentlyContinue | Where-Object { $_.Extension -in '.exe', '.dll' })
if ($files.Count -eq 0) { Write-Error "No binaries in $Dir."; exit 1 }
if (-not (Get-Command dumpbin -ErrorAction SilentlyContinue)) { Write-Error 'dumpbin not found.'; exit 1 }
$bad = 0
foreach ($f in $files) {
    $text = & dumpbin /dependents $f.FullName
    if ($LASTEXITCODE -ne 0) { Write-Error "dumpbin failed on $($f.Name)"; exit 1 }
    $deps = @($text | Where-Object { $_ -match '^\s+\S+\.dll\s*$' } | ForEach-Object { $_.Trim() })
    if ($deps.Count -eq 0) { Write-Error "dumpbin listed no imports for $($f.Name)"; exit 1 }
    $unresolved = $deps | Where-Object {
        $_ -notmatch '^(api-ms-|ext-ms-)' -and
        -not (Test-Path (Join-Path $Dir $_)) -and
        -not (Test-Path (Join-Path "$env:SystemRoot\System32" $_))
    }
    Write-Host "$($f.Name): $($deps.Count) imports, unresolved: $(@($unresolved) -join ', ')"
    foreach ($u in $unresolved) {
        if ($driverDlls -notcontains $u) { Write-Host "NOT ALLOWED: $($f.Name) -> $u"; $bad = 1 }
    }
}
exit $bad
