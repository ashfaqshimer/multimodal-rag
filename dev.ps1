# Local development: start Qdrant, the API (:8000) and the UI (:3000) together.
# Usage (from the repo root):  .\dev.ps1
# Ctrl+C stops the API and UI; Qdrant keeps running (stop it with `docker compose down`).
# Assumes one-time setup from README.md "Run" is done (venv, .env, index built).
$ErrorActionPreference = 'Stop'

$Root = $PSScriptRoot
$Rag  = Join-Path $Root 'rag'
$Web  = Join-Path $Root 'web'
$Py   = Join-Path $Rag '.venv\Scripts\python.exe'

if (-not (Test-Path $Py)) { Write-Error 'No Python venv at rag\.venv. Do the setup in README.md first.' }
if (-not (Test-Path (Join-Path $Rag '.env'))) { Write-Error 'Missing rag\.env (copy rag\.env.example and add keys).' }
if (-not (Test-Path (Join-Path $Web '.env.local'))) { Copy-Item (Join-Path $Web '.env.example') (Join-Path $Web '.env.local') }
if (-not (Test-Path (Join-Path $Web 'node_modules'))) { Push-Location $Web; try { npm install } finally { Pop-Location } }

foreach ($port in 8000, 3000) {
    $busy = Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($busy) {
        $name = (Get-Process -Id $busy.OwningProcess -ErrorAction SilentlyContinue).ProcessName
        Write-Error "Port $port is already in use by $name (pid $($busy.OwningProcess)). Stop it first: Stop-Process -Id $($busy.OwningProcess)"
    }
}

Write-Host '==> Qdrant' -ForegroundColor Cyan
docker compose -f (Join-Path $Root 'docker-compose.yml') up -d
if ($LASTEXITCODE -ne 0) { Write-Error 'docker compose failed. Is Docker Desktop running?' }

$procs = @()
try {
    Write-Host '==> API  http://localhost:8000  (health: /health)' -ForegroundColor Cyan
    $procs += Start-Process -FilePath $Py -ArgumentList '-m', 'uvicorn', 'app.server:app', '--port', '8000', '--reload' `
        -WorkingDirectory $Rag -NoNewWindow -PassThru

    Write-Host '==> UI   http://localhost:3000' -ForegroundColor Cyan
    $procs += Start-Process -FilePath 'npm.cmd' -ArgumentList 'run', 'dev' -WorkingDirectory $Web -NoNewWindow -PassThru

    Write-Host '==> Running. Press Ctrl+C to stop.' -ForegroundColor Green
    # Return as soon as either process dies, so the other one is stopped too
    while (-not ($procs | Where-Object HasExited)) { Start-Sleep -Milliseconds 500 }
    $dead = $procs | Where-Object HasExited | Select-Object -First 1
    Write-Host "A process exited (pid $($dead.Id)). Shutting down." -ForegroundColor Yellow
}
finally {
    Write-Host '==> Stopping API and UI' -ForegroundColor Cyan
    foreach ($p in $procs) {
        # /T kills the whole tree (uvicorn reloader worker, npm -> node children)
        if (-not $p.HasExited) { taskkill /F /T /PID $p.Id 2>&1 | Out-Null }
    }
}
