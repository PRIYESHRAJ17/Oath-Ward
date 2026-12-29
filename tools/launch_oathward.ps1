<#
.SYNOPSIS
  Oath Ward offline stage launcher (Windows PowerShell 5.1).
.DESCRIPTION
  Starts the Oath Ward Python API backend (`OATHWARD_WARMUP=1`) and the Node
  static/proxy frontend (`frontend\server.mjs`), polls
  `http://127.0.0.1:<FrontendPort>/api/v2/health`, and prints stage URLs.
  Keeps running and cleanly terminates both child processes on Ctrl+C unless
  `-NoWait` is specified.
#>
[CmdletBinding()]
param(
  [int]$BackendPort = 8000,
  [int]$FrontendPort = 3000,
  [int]$HealthTimeoutSec = 30,
  [switch]$NoWait
)

$ErrorActionPreference = 'Stop'

$RepoRoot = Split-Path -Parent $PSScriptRoot
$PythonExe = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$ApiScript = Join-Path $RepoRoot 'api_server.py'
$FrontendDir = Join-Path $RepoRoot 'frontend'
$ServerScript = Join-Path $FrontendDir 'server.mjs'

if (-not (Test-Path -LiteralPath $PythonExe)) {
  throw "Python venv not found at '$PythonExe'."
}
if (-not (Test-Path -LiteralPath $ApiScript)) {
  throw "Backend entrypoint not found at '$ApiScript'."
}
if (-not (Test-Path -LiteralPath $ServerScript)) {
  throw "Frontend server not found at '$ServerScript'."
}

$NodeCmd = Get-Command 'node' -ErrorAction SilentlyContinue
if (-not $NodeCmd) {
  throw 'Node.js executable (node) was not found on PATH.'
}

function Stop-ChildProcess {
  param([System.Diagnostics.Process]$Proc)
  if ($null -ne $Proc) {
    try {
      if (-not $Proc.HasExited) {
        & taskkill.exe /PID $Proc.Id /T /F 2>$null | Out-Null
      }
    } catch {
      # Best-effort cleanup
    }
  }
}

function Quote-WinArg {
  param([string]$Value)
  return '"' + $Value.Replace('"', '\"') + '"'
}

$env:OATHWARD_WARMUP = '1'
$env:BACKEND_HOST = '127.0.0.1'
$env:BACKEND_PORT = [string]$BackendPort
$env:HOST = '127.0.0.1'
$env:PORT = [string]$FrontendPort
$env:BACKEND_URL = "http://127.0.0.1:$BackendPort"

$BackendProc = $null
$FrontendProc = $null
$KeepRunning = $false

try {
  $ProcStyleArgs = if ($NoWait) { @{ WindowStyle = 'Hidden' } } else { @{ NoNewWindow = $true } }

  Write-Host "Starting Oath Ward backend on http://127.0.0.1:$BackendPort (OATHWARD_WARMUP=1)..."
  $BackendProc = Start-Process -FilePath $PythonExe -ArgumentList (Quote-WinArg $ApiScript) -WorkingDirectory $RepoRoot -PassThru @ProcStyleArgs
  # Cache native handle so ExitCode is populated reliably in Windows PowerShell 5.1
  $null = $BackendProc.Handle

  Write-Host "Starting Oath Ward frontend on http://127.0.0.1:$FrontendPort (proxy -> $($env:BACKEND_URL))..."
  $FrontendProc = Start-Process -FilePath $NodeCmd.Source -ArgumentList (Quote-WinArg $ServerScript) -WorkingDirectory $FrontendDir -PassThru @ProcStyleArgs
  $null = $FrontendProc.Handle

  $HealthUrl = "http://127.0.0.1:$FrontendPort/api/v2/health"
  $Deadline = (Get-Date).AddSeconds($HealthTimeoutSec)
  $Healthy = $false

  Write-Host "Polling $HealthUrl ..."
  while ((Get-Date) -lt $Deadline) {
    if ($BackendProc.HasExited) {
      $BackendProc.WaitForExit()
      throw "Backend process exited early with code $($BackendProc.ExitCode)."
    }
    if ($FrontendProc.HasExited) {
      $FrontendProc.WaitForExit()
      throw "Frontend process exited early with code $($FrontendProc.ExitCode)."
    }
    try {
      $Resp = Invoke-WebRequest -Uri $HealthUrl -UseBasicParsing -TimeoutSec 3
      if ($Resp.StatusCode -eq 200) {
        $Healthy = $true
        break
      }
    } catch {
      Start-Sleep -Milliseconds 500
    }
  }

  if (-not $Healthy) {
    throw "Health check timed out after $HealthTimeoutSec seconds at $HealthUrl."
  }

  Write-Host ''
  Write-Host 'Oath Ward Stage Stack READY:' -ForegroundColor Green
  Write-Host "  3D Showcase:      http://127.0.0.1:$FrontendPort/"
  Write-Host "  Control Console:  http://127.0.0.1:$FrontendPort/console.html"
  Write-Host "  Offline Verifier: http://127.0.0.1:$FrontendPort/offline-verifier"
  Write-Host "  API v2 Health:    $HealthUrl"
  Write-Host "  Backend PID:      $($BackendProc.Id) | Frontend PID: $($FrontendProc.Id)"

  if ($NoWait) {
    $KeepRunning = $true
    Write-Host 'Detached mode (-NoWait): stop PIDs above when finished.'
  } else {
    Write-Host 'Press Ctrl+C to stop both Oath Ward servers.'
    while (-not $BackendProc.HasExited -and -not $FrontendProc.HasExited) {
      Start-Sleep -Milliseconds 500
    }
    if ($BackendProc.HasExited) {
      $BackendProc.WaitForExit()
      Write-Warning "Backend process exited with code $($BackendProc.ExitCode)."
    }
    if ($FrontendProc.HasExited) {
      $FrontendProc.WaitForExit()
      Write-Warning "Frontend process exited with code $($FrontendProc.ExitCode)."
    }
  }
} finally {
  if (-not $KeepRunning) {
    Stop-ChildProcess -Proc $FrontendProc
    Stop-ChildProcess -Proc $BackendProc
  }
}
