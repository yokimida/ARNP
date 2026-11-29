[CmdletBinding()]
param(
    [ValidateSet('Auto', 'Cuda', 'Cpu')]
    [string]$Device = 'Auto',
    [string]$PythonPath = '',
    [switch]$SkipTests
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$venvPath = Join-Path $projectRoot '.venv'
$venvPython = Join-Path $venvPath 'Scripts\python.exe'
$torchVersion = '2.9.1'

function Find-SupportedPython {
    param([string]$PreferredPath)
    $candidates = @()
    if ($PreferredPath) {
        $candidates += [pscustomobject]@{ Executable = $PreferredPath; Prefix = @() }
    } else {
        $launcher = Get-Command 'py.exe' -ErrorAction SilentlyContinue
        if ($launcher) {
            foreach ($minor in @('3.11', '3.12', '3.13', '3.10')) {
                $candidates += [pscustomobject]@{ Executable = $launcher.Source; Prefix = @("-$minor") }
            }
        }
        foreach ($name in @('python.exe', 'python3.exe')) {
            $command = Get-Command $name -ErrorAction SilentlyContinue
            if ($command -and $command.Source -notlike '*\Microsoft\WindowsApps\*') {
                $candidates += [pscustomobject]@{ Executable = $command.Source; Prefix = @() }
            }
        }
        $localPython = Join-Path $env:LOCALAPPDATA 'Programs\Python'
        if (Test-Path -LiteralPath $localPython) {
            foreach ($directory in (Get-ChildItem -LiteralPath $localPython -Directory -Filter 'Python3*')) {
                $candidate = Join-Path $directory.FullName 'python.exe'
                if (Test-Path -LiteralPath $candidate) {
                    $candidates += [pscustomobject]@{ Executable = $candidate; Prefix = @() }
                }
            }
        }
    }
    foreach ($candidate in $candidates) {
        try {
            $prefix = @($candidate.Prefix)
            $probe = @(& $candidate.Executable @prefix -c 'import sys; assert sys.version_info.major == 3 and 10 <= sys.version_info.minor <= 13; print(sys.executable)' 2>$null)
            if ($LASTEXITCODE -eq 0 -and $probe.Count -gt 0) { return [string]$probe[-1] }
        } catch { continue }
    }
    throw 'No se encontro Python 3.10-3.13. Instale Python de https://www.python.org/downloads/windows/ (recomendado: 3.11) o use -PythonPath C:\ruta\python.exe. El script no modifica Python global.'
}

function Invoke-ProjectPython {
    param([Parameter(Mandatory = $true)][string[]]$Arguments)
    & $venvPython @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Python termino con codigo $LASTEXITCODE. Revise el mensaje anterior." }
}

Push-Location -LiteralPath $projectRoot
try {
    if (-not (Test-Path -LiteralPath $venvPython)) {
        $basePython = Find-SupportedPython -PreferredPath $PythonPath
        Write-Host "Creando entorno local con $basePython"
        & $basePython -m venv $venvPath
        if ($LASTEXITCODE -ne 0) { throw 'No se pudo crear .venv.' }
    }
    Invoke-ProjectPython -Arguments @('-c', 'import sys; assert sys.version_info.major == 3 and 10 <= sys.version_info.minor <= 13, "Se necesita Python 3.10-3.13"; print(sys.version)')

    $smi = Get-Command 'nvidia-smi.exe' -ErrorAction SilentlyContinue
    $gpuPresent = $false
    if ($smi) {
        $gpuInfo = @(& $smi.Source --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null)
        $gpuPresent = $LASTEXITCODE -eq 0 -and $gpuInfo.Count -gt 0
        if ($gpuPresent) { Write-Host ('GPU detectada: ' + ($gpuInfo -join '; ')) }
    }
    if ($Device -eq 'Cuda' -and -not $gpuPresent) {
        throw 'Se solicito CUDA pero nvidia-smi no detecta una GPU. Instale/revise el controlador NVIDIA o ejecute -Device Cpu.'
    }
    $useCuda = $Device -eq 'Cuda' -or ($Device -eq 'Auto' -and $gpuPresent)
    $wheelFlavor = if ($useCuda) { 'cu128' } else { 'cpu' }
    $wheelIndex = "https://download.pytorch.org/whl/$wheelFlavor"
    Write-Host "Instalando PyTorch $torchVersion ($wheelFlavor). No se descargan modelos ni datasets."
    Invoke-ProjectPython -Arguments @('-m', 'pip', 'install', '--upgrade', 'pip')
    # El sufijo local evita que pip considere equivalente una instalacion CPU previa.
    Invoke-ProjectPython -Arguments @('-m', 'pip', 'install', '--no-cache-dir', "torch==$torchVersion+$wheelFlavor", '--index-url', $wheelIndex)
    Invoke-ProjectPython -Arguments @('-m', 'pip', 'install', '--no-cache-dir', '-e', '.[dev]')

    $checkCuda = if ($useCuda) { 'True' } else { 'False' }
    $verification = @"
import json, torch
required_cuda = $checkCuda
available = torch.cuda.is_available()
info = {'torch': torch.__version__, 'cuda_compiled': torch.version.cuda, 'cuda_available': available}
if available:
    x = torch.ones(32, device='cuda')
    assert x.sum().item() == 32
    info['gpu'] = torch.cuda.get_device_name(0)
    info['vram_total_gib'] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
print(json.dumps(info, indent=2))
if required_cuda and not available:
    raise SystemExit('CUDA no esta disponible en PyTorch. Revise el controlador NVIDIA o reinstale con -Device Cpu.')
"@
    Invoke-ProjectPython -Arguments @('-c', $verification)
    if (-not $SkipTests) {
        Invoke-ProjectPython -Arguments @('-m', 'pytest', '-q')
    }
    Write-Host 'Instalacion verificada. Abra el panel con .\scripts\run_app.ps1'
} finally {
    Pop-Location
}
