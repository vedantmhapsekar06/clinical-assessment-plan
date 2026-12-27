# Starts the app at http://localhost:8090
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) {
    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
}
if ((Test-Path models\biogpt-ap-lora\adapter_config.json) -and -not (Test-Path .venv\Lib\site-packages\peft)) {
    Write-Host "Trained adapter found. Installing the packages that run BioGPT (large download, once)."
    .\.venv\Scripts\python.exe -m pip install -r requirements-model.txt
}
if (-not (Test-Path .env)) { Copy-Item .env.example .env; Write-Host "Created .env. Add your Groq key to it, then start again to use Groq." }
Start-Process http://localhost:8090
.\.venv\Scripts\python.exe -m uvicorn clinic.server:app --host 127.0.0.1 --port 8090
