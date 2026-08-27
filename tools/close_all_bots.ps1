param(
    [switch]$Quiet
)

$ErrorActionPreference = 'SilentlyContinue'
$ids = New-Object 'System.Collections.Generic.HashSet[int]'

function Add-ProcessId {
    param([int]$ProcessId)
    if ($ProcessId -gt 0 -and $ProcessId -ne $PID) {
        [void]$ids.Add($ProcessId)
    }
}

# GUI windows from current and older releases.
Get-Process | Where-Object {
    $_.MainWindowTitle -match '(?i)SUPERHOT\s+Sentry'
} | ForEach-Object { Add-ProcessId $_.Id }

# Python/pythonw launchers and possible packaged EXE names. Do not touch SUPERHOT.exe itself.
Get-CimInstance Win32_Process | Where-Object {
    $name = [string]$_.Name
    $command = ([string]$_.CommandLine) + ' ' + ([string]$_.ExecutablePath)
    $isPython = $name -match '(?i)^pythonw?\.exe$'
    $isPackagedBot = $name -match '(?i)^(superhot[ _-]*sentry(?:[ _-]*ai)?|sentry[ _-]*ai)\.exe$'
    $looksLikeSentry = $command -match '(?i)(SUPERHOT[_\s-]*Sentry|superhot_sentry_ai|[\\/]superhot_sentry[\\/]|SUPERHOT_Sentry_AI_OneClick)'
    ($isPython -and $looksLikeSentry) -or $isPackagedBot
} | ForEach-Object { Add-ProcessId ([int]$_.ProcessId) }

$closed = 0
foreach ($processId in @($ids)) {
    $process = Get-Process -Id $processId -ErrorAction SilentlyContinue
    if (-not $process) { continue }

    if (-not $Quiet) {
        Write-Host ("Closing PID {0}: {1}" -f $process.Id, $process.ProcessName)
    }

    try {
        if ($process.MainWindowHandle -ne 0) {
            [void]$process.CloseMainWindow()
            if ($process.WaitForExit(900)) {
                $closed++
                continue
            }
        }
    } catch {}

    Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
    Start-Sleep -Milliseconds 80
    if (-not (Get-Process -Id $process.Id -ErrorAction SilentlyContinue)) {
        $closed++
    }
}

if (-not $Quiet) {
    if ($closed -gt 0) {
        Write-Host "Closed SUPERHOT Sentry processes: $closed" -ForegroundColor Green
    } else {
        Write-Host 'No running SUPERHOT Sentry processes were found.' -ForegroundColor Yellow
    }
}

exit 0
