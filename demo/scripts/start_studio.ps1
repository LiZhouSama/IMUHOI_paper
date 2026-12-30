<#
.SYNOPSIS
    One-click Windows launcher for IMUHOI Capture Studio (WSL backend + Browser + Windows .NET Relay).

.DESCRIPTION
    1. Checks if the WSL backend is already running on http://127.0.0.1:$HttpPort.
    2. If not, launches WSL demo/launch.sh in the background (logging to demo/logs/backend.log)
       and waits up to 45 s for /api/status to respond.
    3. Opens http://127.0.0.1:$HttpPort in the default browser.
    4. Runs win_sensor_relay.ps1 in the foreground with -ExitOnServerShutdown so clicking
       "Stop Backend" in the web UI gracefully releases COM ports and closes this window,
       and pressing Ctrl+C here gracefully shuts down the WSL backend too.
#>

[CmdletBinding()]
param(
    [string]$ComPort = "AUTO",
    [int]$Baud = 115200,
    [int]$UdpPort = 9763,
    [int]$HttpPort = 8765,
    [int]$RelayPort = 17900,
    [switch]$NoBrowser,
    [switch]$DisableSerial,
    [switch]$DisableUdp
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

function Convert-WinPathToWsl {
    param([string]$WinPath)
    $full = [System.IO.Path]::GetFullPath($WinPath)
    if ($full -match '^([A-Za-z]):\\(.*)$') {
        $drive = $Matches[1].ToLowerInvariant()
        $rest = $Matches[2].Replace('\', '/')
        return "/mnt/$drive/$rest"
    }
    throw "Cannot convert Windows path to WSL /mnt path: $WinPath"
}

function Get-StudioStatus {
    param([int]$Port, [int]$TimeoutSec = 2)
    try {
        return Invoke-RestMethod -Uri ("http://127.0.0.1:{0}/api/status" -f $Port) -Method Get -TimeoutSec $TimeoutSec -ErrorAction Stop
    } catch {
        return $null
    }
}

$demoDirWin = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$demoDirWsl = Convert-WinPathToWsl -WinPath $demoDirWin
$launchShWsl = "$demoDirWsl/launch.sh"
$logDirWin = Join-Path $demoDirWin "logs"
$logFileWin = Join-Path $logDirWin "backend.log"
$logFileWsl = "$demoDirWsl/logs/backend.log"
$studioUrl = "http://127.0.0.1:$HttpPort"

Write-Host "==================================================================" -ForegroundColor DarkCyan
Write-Host " IMUHOI Capture Studio - 1-Click Launcher" -ForegroundColor Cyan
Write-Host (" Studio URL  : {0}" -f $studioUrl) -ForegroundColor Gray
Write-Host (" WSL Launch  : {0}" -f $launchShWsl) -ForegroundColor Gray
Write-Host (" Backend Log : {0}" -f $logFileWin) -ForegroundColor Gray
Write-Host "==================================================================" -ForegroundColor DarkCyan

$status = Get-StudioStatus -Port $HttpPort -TimeoutSec 2
$startedBackend = $false
$backendProc = $null
$relayAlreadyConnected = $false

if ($null -ne $status) {
    Write-Host ("[Launcher] Studio backend is already running at {0}" -f $studioUrl) -ForegroundColor Green
    try {
        if ($status.health -and $status.health.relay -and $status.health.relay.connected) {
            $relayAlreadyConnected = $true
        }
    } catch {}
} else {
    New-Item -ItemType Directory -Force -Path $logDirWin | Out-Null
    Write-Host "[Launcher] Starting WSL Conda SAGE studio backend in background..." -ForegroundColor Cyan
    $wslInner = "mkdir -p '$demoDirWsl/logs' && exec bash '$launchShWsl' > '$logFileWsl' 2>&1"
    $wslArgs = "-e bash -lc `"$wslInner`""
    $backendProc = Start-Process -FilePath "wsl.exe" -ArgumentList $wslArgs -WindowStyle Hidden -PassThru
    $startedBackend = $true

    $deadline = [DateTime]::UtcNow.AddSeconds(45)
    $attempt = 0
    while ([DateTime]::UtcNow -lt $deadline) {
        Start-Sleep -Milliseconds 500
        $attempt++
        $status = Get-StudioStatus -Port $HttpPort -TimeoutSec 2
        if ($null -ne $status) {
            Write-Host ("[Launcher] Studio backend is ready ({0:F1}s)!" -f ($attempt * 0.5)) -ForegroundColor Green
            break
        }
        if ($null -ne $backendProc -and $backendProc.HasExited) {
            Write-Host ("[Launcher] ERROR: WSL backend exited early (code {0})." -f $backendProc.ExitCode) -ForegroundColor Red
            if (Test-Path $logFileWin) {
                Write-Host "--- Last 25 lines of demo/logs/backend.log ---" -ForegroundColor Yellow
                Get-Content -Path $logFileWin -Tail 25
            }
            exit 1
        }
        if (($attempt % 6) -eq 0) {
            Write-Host ("[Launcher] Waiting for backend startup ({0}s / 45s)..." -f [int]($attempt * 0.5)) -ForegroundColor DarkGray
        }
    }

    if ($null -eq $status) {
        Write-Host "[Launcher] ERROR: Timed out waiting 45s for studio backend." -ForegroundColor Red
        if (Test-Path $logFileWin) {
            Write-Host "--- Last 25 lines of demo/logs/backend.log ---" -ForegroundColor Yellow
            Get-Content -Path $logFileWin -Tail 25
        }
        exit 1
    }
}

if (-not $NoBrowser.IsPresent) {
    Write-Host ("[Launcher] Opening {0} in default browser..." -f $studioUrl) -ForegroundColor Cyan
    Start-Process $studioUrl
}

if ($relayAlreadyConnected) {
    Write-Host "[Launcher] Windows sensor relay is already connected. Launcher done." -ForegroundColor Green
    exit 0
}

$relayScript = Join-Path $PSScriptRoot "win_sensor_relay.ps1"
$relayParams = @{
    ComPort              = $ComPort
    Baud                 = $Baud
    UdpPort              = $UdpPort
    WslHost              = "127.0.0.1"
    WslPort              = $RelayPort
    ExitOnServerShutdown = $true
}
if ($DisableSerial.IsPresent) { $relayParams["DisableSerial"] = $true }
if ($DisableUdp.IsPresent) { $relayParams["DisableUdp"] = $true }

try {
    Write-Host "[Launcher] Starting Windows .NET dual-sensor relay (Ctrl+C stops both relay and backend)..." -ForegroundColor Cyan
    & $relayScript @relayParams
} finally {
    # Brief pause so a browser-initiated backend shutdown finishes before we check liveness.
    Start-Sleep -Milliseconds 350
    # If the user clicked "Stop Backend" in the web UI, the backend is already shutting down
    # (or already stopped). If the user pressed Ctrl+C in this window, tell the backend to stop too.
    $stillAlive = Get-StudioStatus -Port $HttpPort -TimeoutSec 1
    if ($null -ne $stillAlive) {
        Write-Host "[Launcher] Sending graceful shutdown to WSL backend..." -ForegroundColor Yellow
        try {
            $body = '{"force":false}'
            $resp = Invoke-RestMethod -Uri ("http://127.0.0.1:{0}/api/server/shutdown" -f $HttpPort) `
                -Method Post `
                -ContentType "application/json" `
                -Body $body `
                -TimeoutSec 2 `
                -ErrorAction Stop
            Write-Host "[Launcher] WSL backend shutdown acknowledged." -ForegroundColor Green
        } catch {
            Write-Host ("[Launcher] Note: backend shutdown request returned: {0}" -f $_.Exception.Message) -ForegroundColor DarkYellow
        }
    } else {
        Write-Host "[Launcher] Studio backend stopped cleanly." -ForegroundColor Green
    }
}
