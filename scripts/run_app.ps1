[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8501
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$projectRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$venvPython = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    throw 'Falta el entorno .venv. Ejecute primero .\scripts\install_windows.ps1.'
}
# En equipos de 8 GB, limitar paralelismo evita buffers y procesos innecesarios.
$env:OMP_NUM_THREADS = '2'
$env:MKL_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
Push-Location -LiteralPath $projectRoot
try {
    & $venvPython -m streamlit run app.py --server.address 127.0.0.1 --server.port $Port --browser.gatherUsageStats false
    if ($LASTEXITCODE -ne 0) { throw "Streamlit termino con codigo $LASTEXITCODE." }
} finally {
    Pop-Location
}
