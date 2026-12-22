#Requires -Version 5.1
# Start the local Lumen dashboard and open it in the default browser.
# USB camera monitoring is enabled; its controls need a signed-in Admin account.
# -Live opens the Live Monitoring page directly. Close the window to stop Lumen.
[CmdletBinding()]
param(
    [switch]$Live,
    [switch]$NoOpen
)

$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
$port = 8501
$page = if ($Live) { 'live-monitoring' } else { '' }
$url = "http://127.0.0.1:$port/$page"

try {
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
        throw "Python environment not found: $python"
    }

    $listener = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
        Select-Object -First 1
    if ($listener) {
        $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
        $app = Join-Path $root 'src\lumen\dashboard\'
        if ("$($owner.CommandLine)".IndexOf($app, [StringComparison]::OrdinalIgnoreCase) -lt 0) {
            throw "Port $port is used by another program (process $($listener.OwningProcess)). Close it and try again."
        }
        Write-Host "Lumen is already running at $url"
        if (-not $NoOpen) { Start-Process $url }
        return
    }

    Set-Location -LiteralPath $root
    $env:LUMEN_DASHBOARD_USB_CAMERA = 'true'
    $env:LUMEN_USB_MODEL_ROOT = $root
    if (-not $NoOpen) {
        # Open the browser only once the dashboard answers.
        $null = Start-Job -ArgumentList $port, $url -ScriptBlock {
            param($port, $url)
            for ($i = 0; $i -lt 120; $i++) {
                try {
                    $null = Invoke-WebRequest "http://127.0.0.1:$port/_stcore/health" -UseBasicParsing -TimeoutSec 2
                    Start-Process $url
                    return
                } catch { Start-Sleep -Milliseconds 500 }
            }
        }
    }
    Write-Host "Starting Lumen at $url"
    Write-Host 'Keep this window open while you use Lumen. Close it to stop.'
    & $python -m lumen dashboard --port $port
    if ($LASTEXITCODE -ne 0) { throw "Lumen stopped with exit code $LASTEXITCODE." }
} catch {
    Write-Host ''
    Write-Host "Lumen could not start: $($_.Exception.Message)" -ForegroundColor Red
    if (-not $NoOpen) { $null = Read-Host 'Press Enter to close' }
    exit 1
}
