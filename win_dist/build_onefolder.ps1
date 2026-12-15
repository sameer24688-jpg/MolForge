# Build a portable Windows onedir bundle (no Python install needed by the
# recipient). Run from the repo root:
#   powershell -ExecutionPolicy Bypass -File win_dist\build_onefolder.ps1
#
# Output:
#   dist\MolForge\                        MolForge.exe + molforge-cli.exe + _internal\
#   dist\MolForge-<version>-win64-portable.zip   the shareable archive
#
# The `dev` extra must be installed (plan section 2): uv pip install -e ".[dev]".

param(
    [string]$PythonExe = ""
)

$RepoRoot = Split-Path -Parent $PSScriptRoot
Set-Location $RepoRoot

# git and PyInstaller write progress to stderr. Under Windows PowerShell 5.1 a
# non-empty stderr becomes an ErrorRecord that aborts the script when the caller
# redirects it (or under EA=Stop), so keep errors non-fatal and gate on the
# explicit $LASTEXITCODE checks below instead.
$ErrorActionPreference = "Continue"
$PSNativeCommandUseErrorActionPreference = $false

function Resolve-Py {
    param([string]$Candidate)
    if (-not $Candidate) { return $null }
    if ((Test-Path -LiteralPath $Candidate) -and ($Candidate -match "\.exe$")) {
        return (Resolve-Path -LiteralPath $Candidate).Path
    }
    return $null
}

$Py = Resolve-Py $PythonExe
if (-not $Py) {
    foreach ($c in @(
        (Join-Path $RepoRoot ".venv\Scripts\python.exe"),
        (Join-Path $RepoRoot ".venv312\Scripts\python.exe")
    )) {
        $Py = Resolve-Py $c
        if ($Py) { break }
    }
}
if (-not $Py) {
    throw "Python not found. Create .venv (uv venv .venv --python 3.12) or pass -PythonExe."
}
Write-Host "Using Python: $Py"

# PyInstaller comes from the `dev` extra; install it only when missing.
& $Py -c "import PyInstaller" 2>$null
if ($LASTEXITCODE -ne 0) {
    Write-Host "[deps] Installing the project with the dev extra (PyInstaller) ..."
    & $Py -m pip install -q -e ".[dev]"
    if ($LASTEXITCODE -ne 0) { throw "dependency install failed (exit $LASTEXITCODE)" }
}

# Deterministic build record (P8.8): SOURCE_DATE_EPOCH from the commit time, so
# two builds of the same commit produce an identical build_info.json.
$Epoch = (& git show -s '--format=%ct' HEAD 2>$null | Select-Object -Last 1)
if ($Epoch -and ($Epoch.Trim() -match "^\d+$")) {
    $env:SOURCE_DATE_EPOCH = $Epoch.Trim()
    Write-Host "[env] SOURCE_DATE_EPOCH=$($Epoch.Trim())"
} else {
    Write-Host "[warn] no git commit time available; build_info date falls back to 'unknown'"
}

Write-Host "[build_info] Generating dist build_info.json (pre-build, bundled by the spec) ..."
& $Py (Join-Path $RepoRoot "scripts\write_build_info.py") --out (Join-Path $RepoRoot "build_info.json")
if ($LASTEXITCODE -ne 0) { throw "build_info generation failed (exit $LASTEXITCODE)" }

$Spec = Join-Path $PSScriptRoot "MolForge.spec"
Write-Host "[pyinstaller] $Spec"
& $Py -m PyInstaller --noconfirm --clean $Spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed (exit $LASTEXITCODE)" }

$DistDir = Join-Path $RepoRoot "dist\MolForge"
$OutExe = Join-Path $DistDir "MolForge.exe"
if (-not (Test-Path -LiteralPath $OutExe)) { throw "Expected exe missing: $OutExe" }

Write-Host "[build_info] Writing build_info.json next to the exe ..."
& $Py (Join-Path $RepoRoot "scripts\write_build_info.py") --out (Join-Path $DistDir "build_info.json")
if ($LASTEXITCODE -ne 0) { throw "build_info copy failed (exit $LASTEXITCODE)" }

# User-facing docs next to the exe (PyInstaller places `datas` under _internal\).
foreach ($doc in @("README.md", "PRIVACY.md", "CHEMISTRY_POLICY.md", "CHANGELOG.md", "LICENSE", "TESTING.md")) {
    $fromInternal = Join-Path $DistDir "_internal\$doc"
    $dest = Join-Path $DistDir $doc
    if (Test-Path -LiteralPath $fromInternal) {
        Copy-Item -LiteralPath $fromInternal -Destination $dest -Force
    } elseif (Test-Path -LiteralPath (Join-Path $RepoRoot $doc)) {
        Copy-Item -LiteralPath (Join-Path $RepoRoot $doc) -Destination $dest -Force
    }
}

# Streamlit reads its theme/headless config from `$CWD/.streamlit/config.toml`.
# PyInstaller lands `datas` under `_internal\`, and the launcher cd's to the
# bundle root, so mirror that one file at the root where Streamlit looks.
$InternalStreamlit = Join-Path $DistDir "_internal\.streamlit"
if (Test-Path -LiteralPath (Join-Path $InternalStreamlit "config.toml")) {
    $RootStreamlit = Join-Path $DistDir ".streamlit"
    New-Item -ItemType Directory -Force -Path $RootStreamlit | Out-Null
    Copy-Item -LiteralPath (Join-Path $InternalStreamlit "config.toml") `
        -Destination (Join-Path $RootStreamlit "config.toml") -Force
}

# Portable launcher: cmd.exe cannot use a UNC working dir, so cd to the folder.
$PortableBat = "@echo off`r`ncd /d `"%~dp0`"`r`nstart `"`" `"%~dp0MolForge.exe`"`r`n"
Set-Content -LiteralPath (Join-Path $DistDir "Run MolForge.bat") -Value $PortableBat -Encoding ASCII

# A .bat file cannot carry an icon of its own. Ship a shortcut that targets the
# bat and uses the MolForge icon (MolForge.exe embeds the same multi-size icon),
# so the launcher shows the logo in Explorer instead of the generic cmd glyph.
try {
    $Shell = New-Object -ComObject WScript.Shell
    $Shortcut = $Shell.CreateShortcut((Join-Path $DistDir "Run MolForge.lnk"))
    $Shortcut.TargetPath = Join-Path $DistDir "Run MolForge.bat"
    $Shortcut.WorkingDirectory = $DistDir
    $Shortcut.IconLocation = "$(Join-Path $DistDir 'MolForge.exe'),0"
    $Shortcut.Description = "MolForge workbench"
    $Shortcut.Save()
} catch {
    Write-Host "[warn] could not create the launcher shortcut: $($_.Exception.Message)"
}

Write-Host ""
Write-Host "[check] Validating the release bundle ..."
& $Py (Join-Path $RepoRoot "scripts\check_release_bundle.py") $DistDir
if ($LASTEXITCODE -ne 0) { throw "Release bundle check failed (exit $LASTEXITCODE)" }

$Version = "0.0.0"
try {
    $info = Get-Content -LiteralPath (Join-Path $DistDir "build_info.json") -Raw | ConvertFrom-Json
    if ($info.version) { $Version = $info.version }
} catch {}
$Zip = Join-Path $RepoRoot "dist\MolForge-$Version-win64-portable.zip"

Write-Host ""
Write-Host "[zip] $Zip ..."
& $Py (Join-Path $RepoRoot "scripts\zip_release.py") $DistDir $Zip
if ($LASTEXITCODE -ne 0) { throw "zip failed (exit $LASTEXITCODE)" }

$sumBytes = (Get-ChildItem -LiteralPath $DistDir -Recurse -File -ErrorAction SilentlyContinue |
    Measure-Object -Property Length -Sum).Sum
$sizeMb = if ($sumBytes) { [math]::Round([double]$sumBytes / 1MB, 1) } else { 0 }
$zipMb = if (Test-Path -LiteralPath $Zip) { [math]::Round((Get-Item -LiteralPath $Zip).Length / 1MB, 1) } else { 0 }

Write-Host ""
Write-Host "Done."
Write-Host "  Folder  : $DistDir  ($sizeMb MB)"
Write-Host "  Launcher: $(Join-Path $DistDir 'Run MolForge.bat')"
Write-Host "  Zip     : $Zip  ($zipMb MB)"
Write-Host "Share the zip; keep _internal\ next to MolForge.exe."
