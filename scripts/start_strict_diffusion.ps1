$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $Python)) {
    throw "Project virtualenv python not found: $Python"
}

Set-Location $Root

& $Python -c "import sys, importlib.util, torch; print('python=' + sys.executable); print('diffusers=' + str(importlib.util.find_spec('diffusers') is not None)); print('accelerate=' + str(importlib.util.find_spec('accelerate') is not None)); print('torch=' + torch.__version__); print('cuda=' + str(torch.cuda.is_available()))"

& $Python -m uvicorn backend.strict_diffusion_service:app --host 127.0.0.1 --port 9001
