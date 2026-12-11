<#
.SYNOPSIS
  Equivalente del Makefile para Windows (PowerShell 5+ / 7+), sin necesidad de "make".

.EXAMPLE
  .\scripts\radioasist.ps1 up            # CPU (PC del equipo)
  .\scripts\radioasist.ps1 up-gpu        # GPU NVIDIA (PC de laboratorio)
  .\scripts\radioasist.ps1 index
  .\scripts\radioasist.ps1 seed
  .\scripts\radioasist.ps1 eval -Gpu
  .\scripts\radioasist.ps1 test
#>
param(
  [Parameter(Position = 0)]
  [ValidateSet("help", "env", "up", "up-gpu", "down", "build", "logs", "ps", "gpu-check", "check-llm", "config-check",
               "index", "index-knowledge", "calibrate", "train-probe", "seed", "seed-reset", "eval", "eval-quick", "test",
               "test-backend", "test-ai", "debug", "screenshots", "public", "public-url", "public-down")]
  [string]$Target = "help",
  [switch]$Gpu
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Base = @("compose")
$GpuArgs = @("compose", "-f", "docker-compose.yml", "-f", "docker-compose.gpu.yml")
$DC = if ($Gpu) { $GpuArgs } else { $Base }

function Invoke-Docker([string[]]$DockerArgs, [switch]$AllowFail) {
  Write-Host "> docker $($DockerArgs -join ' ')" -ForegroundColor DarkGray
  & docker @DockerArgs
  if ($LASTEXITCODE -ne 0 -and -not $AllowFail) { throw "Falló: docker $($DockerArgs -join ' ')" }
}

function Get-EnvPort([string]$Name, [string]$Default) {
  if (Test-Path .env) {
    $line = Select-String -Path .env -Pattern "^$Name=(.+)$" | Select-Object -First 1
    if ($line) { return $line.Matches[0].Groups[1].Value.Trim() }
  }
  return $Default
}

function New-RandomHex([int]$Bytes) {
  $b = New-Object byte[] $Bytes
  [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
  return -join ($b | ForEach-Object { $_.ToString("x2") })
}

function Initialize-Env {
  if (-not (Test-Path .env)) {
    Copy-Item .env.example .env
    Write-Host "Se creó .env a partir de .env.example." -ForegroundColor Yellow
  }
  # Reemplaza las claves de ejemplo (CAMBIAR_...) por valores aleatorios
  $text = Get-Content .env -Raw
  $new = $text -replace '(?m)^JWT_SECRET=CAMBIAR.*$', "JWT_SECRET=$(New-RandomHex 32)" `
               -replace '(?m)^POSTGRES_PASSWORD=CAMBIAR.*$', "POSTGRES_PASSWORD=$(New-RandomHex 16)"
  if ($new -ne $text) {
    [System.IO.File]::WriteAllText((Join-Path $Root ".env"), $new)
    Write-Host "Claves aleatorias generadas en .env (JWT_SECRET / POSTGRES_PASSWORD)." -ForegroundColor Yellow
  }
}

switch ($Target) {
  "help" { Get-Help $PSCommandPath -Detailed | Out-Host }
  "env" { Initialize-Env }
  "up" {
    Initialize-Env
    Invoke-Docker ($Base + @("up", "-d", "--build"))
    Write-Host "Frontend: http://localhost:$(Get-EnvPort FRONTEND_PORT 8088)"
  }
  "up-gpu" {
    Initialize-Env
    Invoke-Docker ($GpuArgs + @("up", "-d", "--build"))
    Write-Host "Frontend: http://localhost:$(Get-EnvPort FRONTEND_PORT 8088)  (GPU)"
  }
  "down" { Invoke-Docker ($Base + @("down")) }
  "build" { Invoke-Docker ($DC + @("build")) }
  "logs" { Invoke-Docker ($Base + @("logs", "-f", "--tail=100")) }
  "ps" { Invoke-Docker ($Base + @("ps")) }
  "gpu-check" {
    Invoke-Docker @("run", "--rm", "--gpus", "all", "nvidia/cuda:12.8.0-base-ubuntu22.04", "nvidia-smi")
    Invoke-Docker ($GpuArgs + @("run", "--rm", "--no-deps", "ai-service", "python", "-c",
        "import torch; print('torch', torch.__version__, 'CUDA', torch.version.cuda, 'disponible:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'sin GPU')"))
    Invoke-Docker ($GpuArgs + @("run", "--rm", "--no-deps", "--entrypoint", "nvidia-smi", "ollama"))
  }
  "check-llm" {
    Invoke-Docker ($Base + @("exec", "ollama", "ollama", "list"))
    Invoke-Docker ($Base + @("exec", "ollama", "ollama", "ps"))
    $info = Invoke-RestMethod "http://localhost:$(Get-EnvPort AI_SERVICE_PORT 8011)/model/info"
    $info.llm | Format-List | Out-Host
  }
  "config-check" {
    Invoke-Docker ($Base + @("config", "--quiet")); Write-Host "docker-compose.yml OK" -ForegroundColor Green
    Invoke-Docker ($GpuArgs + @("config", "--quiet")); Write-Host "docker-compose.yml + docker-compose.gpu.yml OK" -ForegroundColor Green
  }
  "index" {
    Invoke-Docker ($DC + @("stop", "ai-service"))
    try {
      Invoke-Docker ($DC + @("--profile", "tools", "run", "--rm", "indexer"))
      Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/train_probe.py"))
      Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/fit_fusion.py"))
    } finally { Invoke-Docker ($DC + @("start", "ai-service")) }
  }
  "train-probe" {
    Invoke-Docker ($DC + @("stop", "ai-service"))
    try {
      Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/train_probe.py"))
      Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/fit_fusion.py"))
    } finally { Invoke-Docker ($DC + @("start", "ai-service")) }
    Write-Host "Modelo: ai-service\models\probe_v1.pt · curvas: reports\learning_curves.png" -ForegroundColor Green
  }
  "index-knowledge" { Invoke-RestMethod -Method Post "http://localhost:$(Get-EnvPort AI_SERVICE_PORT 8011)/reindex/knowledge" | Out-Host }
  "calibrate" {
    Invoke-Docker ($DC + @("stop", "ai-service"))
    try { Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/calibrate.py")) }
    finally { Invoke-Docker ($DC + @("start", "ai-service")) }
  }
  "seed" { Invoke-Docker ($Base + @("exec", "backend", "python", "-m", "app.seed")) }
  "seed-reset" { Invoke-Docker ($Base + @("exec", "backend", "python", "-m", "app.seed", "--reset")) }
  "eval" {
    Invoke-Docker ($DC + @("stop", "ai-service"))
    try { Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/evaluate.py")) }
    finally { Invoke-Docker ($DC + @("start", "ai-service")) }
    Write-Host "Resultados: reports\metrics.md, reports\metrics.json, reports\*.png y reports\errors\" -ForegroundColor Green
  }
  "eval-quick" {
    Invoke-Docker ($DC + @("stop", "ai-service"))
    try { Invoke-Docker ($DC + @("run", "--rm", "--no-deps", "ai-service", "python", "scripts/evaluate.py", "--n-report", "5", "--n-timing", "3", "--n-boot", "200", "--skip-errors")) }
    finally { Invoke-Docker ($DC + @("start", "ai-service")) }
  }
  "test" {
    & $PSCommandPath test-backend
    & $PSCommandPath test-ai
  }
  "test-backend" {
    Invoke-Docker ($Base + @("run", "--rm", "--no-deps", "-v", "${Root}\backend\tests:/app/tests", "--entrypoint", "python",
        "backend", "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning"))
  }
  "test-ai" {
    Invoke-Docker ($Base + @("run", "--rm", "--no-deps", "-v", "${Root}\ai-service\tests:/app/tests", "ai-service",
        "python", "-m", "pytest", "-q", "tests", "-p", "no:cacheprovider", "-W", "ignore::DeprecationWarning"))
  }
  "debug" { Invoke-Docker ($Base + @("-f", "docker-compose.yml", "-f", "docker-compose.debug.yml", "up", "-d", "ollama")) }
  "screenshots" { Invoke-Docker ($Base + @("--profile", "tools", "run", "--rm", "screenshots")) }
  "public" {
    Invoke-Docker ($Base + @("--profile", "public", "up", "-d", "cloudflared"))
    Write-Host "Esperando la URL del túnel..."; Start-Sleep -Seconds 8
    & $PSCommandPath public-url
  }
  "public-url" {
    $logs = & docker @($Base + @("--profile", "public", "logs", "cloudflared")) 2>&1 | Out-String
    $m = [regex]::Matches($logs, "https://[a-z0-9-]+\.trycloudflare\.com")
    if ($m.Count) { Write-Host $m[$m.Count - 1].Value -ForegroundColor Green } else { Write-Host "Aún no hay URL; reintente en unos segundos." -ForegroundColor Yellow }
  }
  "public-down" { Invoke-Docker ($Base + @("--profile", "public", "stop", "cloudflared")) }
}
