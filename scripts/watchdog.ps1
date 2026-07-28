# watchdog.ps1 — 每 30s 健康检查，连续 3 次失败则重启服务
# 用法: powershell -ExecutionPolicy Bypass -File scripts\watchdog.ps1

param(
    [string]$HealthUrl  = "http://127.0.0.1:8200/health/deep",
    [string]$WorkDir    = $PSScriptRoot + "\..",
    [string]$PythonExe  = "",
    [string]$Module     = "app.main",
    [string]$LogFile    = "",
    [int]   $CheckSec   = 30,
    [int]   $MaxFails   = 3
)

$WorkDir = (Resolve-Path $WorkDir).Path
if (-not $PythonExe) { $PythonExe = Join-Path $WorkDir ".venv\Scripts\python.exe" }
if (-not $LogFile)   { $LogFile   = Join-Path $WorkDir "logs\watchdog.log" }

$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"

function Write-Log([string]$msg) {
    $ts = (Get-Date -Format "yyyy-MM-dd HH:mm:ss")
    $line = "$ts [WATCHDOG] $msg"
    Write-Host $line
    Add-Content -Path $LogFile -Value $line -Encoding UTF8
}

function Get-ServicePid {
    $proc = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
            Where-Object { $_.CommandLine -match [regex]::Escape($Module) } |
            Select-Object -First 1
    return $proc?.ProcessId
}

function Start-Service {
    Write-Log "启动服务..."
    New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null
    Start-Process -FilePath $PythonExe `
        -ArgumentList "-m", $Module `
        -WorkingDirectory $WorkDir `
        -RedirectStandardOutput "$WorkDir\logs\stdout.log" `
        -RedirectStandardError  "$WorkDir\logs\stderr.log" `
        -WindowStyle Hidden
    Start-Sleep -Seconds 12
    $pid = Get-ServicePid
    if ($pid) { Write-Log "服务已启动 PID=$pid" }
    else       { Write-Log "警告：服务启动失败，下次检查重试" }
}

function Stop-Service {
    $pid = Get-ServicePid
    if ($pid) {
        Write-Log "停止旧进程 PID=$pid"
        Stop-Process -Id $pid -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 3
    }
}

function Test-Healthy {
    try {
        $resp = Invoke-RestMethod -Uri $HealthUrl -TimeoutSec 8
        return ($resp.status -eq "ok")
    } catch {
        return $false
    }
}

New-Item -ItemType Directory -Force -Path (Split-Path $LogFile) | Out-Null
Write-Log "Watchdog 启动 | url=$HealthUrl | 检查间隔=${CheckSec}s | 最大失败次数=$MaxFails"

$fails = 0

while ($true) {
    Start-Sleep -Seconds $CheckSec

    $pid = Get-ServicePid
    if (-not $pid) {
        Write-Log "服务进程不存在，立即重启"
        Start-Service
        $fails = 0
        continue
    }

    if (Test-Healthy) {
        if ($fails -gt 0) { Write-Log "服务恢复正常 | 连续失败次数已重置" }
        $fails = 0
    } else {
        $fails++
        Write-Log "健康检查失败 ($fails/$MaxFails) | PID=$pid"
        if ($fails -ge $MaxFails) {
            Write-Log "连续 $fails 次失败，重启服务"
            Stop-Service
            Start-Service
            $fails = 0
        }
    }
}
