param()

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $PSScriptRoot
$LogPath = Join-Path $Root 'install_log.txt'
$MarkerPath = Join-Path $Root '.install_complete_v5.3.0'
$LegacyMarkerPaths = @(
    (Join-Path $Root '.install_complete_v4.8.0')
    (Join-Path $Root '.install_complete_v4.7.0')
    (Join-Path $Root '.install_complete_v4.6.1')
    (Join-Path $Root '.install_complete_v4.3.0')
    (Join-Path $Root '.install_complete_v4.2.0')
    (Join-Path $Root '.install_complete_v4.1.0')
    (Join-Path $Root '.install_complete_v4.0.0')
    (Join-Path $Root '.install_complete_v3.9.0')
    (Join-Path $Root '.install_complete_v3.8.0')
    (Join-Path $Root '.install_complete_v3.7.0')
    (Join-Path $Root '.install_complete_v3.6.0')
    (Join-Path $Root '.install_complete_v3.5.0')
    (Join-Path $Root '.install_complete_v3.4.0')
    (Join-Path $Root '.install_complete_v3.3.7')
    (Join-Path $Root '.install_complete_v3.3.6')
    (Join-Path $Root '.install_complete_v3.3.5')
    (Join-Path $Root '.install_complete_v3.3.2')
    (Join-Path $Root '.install_complete_v3.3.1')
    (Join-Path $Root '.install_complete_v3.3.0')
    (Join-Path $Root '.install_complete_v3.2.0')
    (Join-Path $Root '.install_complete_v3.1.5')
    (Join-Path $Root '.install_complete_v3.1.4')
    (Join-Path $Root '.install_complete_v3.1.3')
    (Join-Path $Root '.install_complete_v3.1.1')
    (Join-Path $Root '.install_complete_v3.0.1')
    (Join-Path $Root '.install_complete_v3.0.0')
    (Join-Path $Root '.install_complete_v2.1.0')
    (Join-Path $Root '.install_complete_v2.0.0')
    (Join-Path $Root '.install_complete_v1.9.1')
    (Join-Path $Root '.install_complete_v1.9.0')
    (Join-Path $Root '.install_complete_v1.8.0')
    (Join-Path $Root '.install_complete_v1.7.0')
    (Join-Path $Root '.install_complete_v1.6.0')
    (Join-Path $Root '.install_complete_v1.5.0')
    (Join-Path $Root '.install_complete_v1.4.0')
    (Join-Path $Root '.install_complete_v1.3.0')
    (Join-Path $Root '.install_complete_v1.2.1')
    (Join-Path $Root '.install_complete_v1.2.0')
)
$RuntimeRoot = Join-Path $env:LOCALAPPDATA 'SHSentryAI'
$SharedRuntime = Join-Path $RuntimeRoot 'persistent-runtime'
$VenvDir = Join-Path $RuntimeRoot 'py311'
$VenvPython = Join-Path $VenvDir 'Scripts\python.exe'
$VenvPythonw = Join-Path $VenvDir 'Scripts\pythonw.exe'
$env:PIP_CACHE_DIR = Join-Path $RuntimeRoot 'pip-cache'
$Requirements = Join-Path $Root 'requirements.txt'
$Validator = Join-Path $Root 'tools\validate_install.py'

$env:PYTHONUTF8 = '1'
$env:PIP_DISABLE_PIP_VERSION_CHECK = '1'
Set-Location -LiteralPath $Root

function Write-Log {
    param(
        [Parameter(Mandatory = $true)][string]$Message,
        [ValidateSet('INFO', 'OK', 'WARN', 'ERROR')][string]$Level = 'INFO'
    )
    $line = "[{0}] [{1}] {2}" -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $Level, $Message
    Write-Host $line
    Add-Content -LiteralPath $LogPath -Value $line -Encoding UTF8
}

function Test-Command {
    param([Parameter(Mandatory = $true)][string]$Name)
    return $null -ne (Get-Command $Name -ErrorAction SilentlyContinue)
}

function Get-PythonExecutable {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Programs\Python\Python311\python.exe'),
        (Join-Path $env:ProgramFiles 'Python311\python.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Python311\python.exe')
    ) | Where-Object { $_ -and (Test-Path -LiteralPath $_) }

    foreach ($candidate in $candidates) {
        try {
            $version = & $candidate -c "import sys; print('.'.join(map(str, sys.version_info[:2])))" 2>$null
            if ($LASTEXITCODE -eq 0 -and [version]$version -ge [version]'3.11') {
                return $candidate
            }
        } catch {}
    }

    if (Test-Command 'py.exe') {
        try {
            $path = & py.exe -3.11 -c "import sys; print(sys.executable)" 2>$null
            if ($LASTEXITCODE -eq 0 -and $path -and (Test-Path -LiteralPath $path.Trim())) {
                return $path.Trim()
            }
        } catch {}
    }

    if (Test-Command 'python.exe') {
        try {
            $path = & python.exe -c "import sys; print(sys.executable if sys.version_info >= (3, 11) else '')" 2>$null
            if ($LASTEXITCODE -eq 0 -and $path -and (Test-Path -LiteralPath $path.Trim())) {
                return $path.Trim()
            }
        } catch {}
    }

    return $null
}

function Install-Python {
    Write-Log 'Python 3.11 was not found. Installing it automatically...'

    if (Test-Command 'winget.exe') {
        Write-Log 'Trying installation through Windows Package Manager...'
        & winget.exe install --id Python.Python.3.11 --exact --scope user --silent --accept-package-agreements --accept-source-agreements --disable-interactivity
        if ($LASTEXITCODE -eq 0) {
            Write-Log 'Python installation through winget completed.' 'OK'
            return
        }
        Write-Log "winget returned code $LASTEXITCODE. Trying the official installer instead." 'WARN'
    }

    $Installer = Join-Path $env:TEMP 'python-3.11.9-amd64.exe'
    $Url = 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe'
    Write-Log 'Downloading the official Python 3.11 installer...'
    Invoke-WebRequest -Uri $Url -OutFile $Installer -UseBasicParsing

    Write-Log 'Installing Python for the current Windows user...'
    $arguments = @(
        '/quiet',
        'InstallAllUsers=0',
        'PrependPath=1',
        'Include_launcher=1',
        'Include_test=0',
        'SimpleInstall=1'
    )
    $process = Start-Process -FilePath $Installer -ArgumentList $arguments -Wait -PassThru
    Remove-Item -LiteralPath $Installer -Force -ErrorAction SilentlyContinue
    if ($process.ExitCode -ne 0) {
        throw "The Python installer returned code $($process.ExitCode)."
    }
    Write-Log 'Python installation completed.' 'OK'
}

function Copy-MissingRuntimeFiles {
    param(
        [Parameter(Mandatory = $true)][string]$Source,
        [Parameter(Mandatory = $true)][string]$Destination
    )
    if (-not (Test-Path -LiteralPath $Source)) { return }
    Get-ChildItem -LiteralPath $Source -Recurse -File -ErrorAction SilentlyContinue | ForEach-Object {
        $relative = $_.FullName.Substring($Source.Length).TrimStart('\')
        $target = Join-Path $Destination $relative
        $targetParent = Split-Path -Parent $target
        New-Item -ItemType Directory -Path $targetParent -Force | Out-Null
        $copy = -not (Test-Path -LiteralPath $target)
        if (-not $copy) {
            try {
                $destinationInfo = Get-Item -LiteralPath $target -Force
                $copy = ($destinationInfo.Length -eq 0 -and $_.Length -gt 0)
            } catch {}
        }
        if ($copy) {
            Copy-Item -LiteralPath $_.FullName -Destination $target -Force
        }
    }
}

function Initialize-PersistentRuntime {
    $localRuntime = Join-Path $Root 'runtime'
    New-Item -ItemType Directory -Path $SharedRuntime -Force | Out-Null

    # First persistent-runtime launch: import the newest neighbouring version with actual learned state.
    $sharedHasLearning = Test-Path -LiteralPath (Join-Path $SharedRuntime 'full_combat_agent_q_v2.json')
    if (-not $sharedHasLearning) {
        $parent = Split-Path -Parent $Root
        $candidates = Get-ChildItem -LiteralPath $parent -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.FullName -ne $Root -and $_.Name -like 'SUPERHOT_Sentry_AI_OneClick_v*' } |
            Sort-Object LastWriteTime -Descending
        foreach ($candidate in $candidates) {
            $candidateRuntime = Join-Path $candidate.FullName 'runtime'
            if ((Test-Path -LiteralPath (Join-Path $candidateRuntime 'full_combat_agent_q_v2.json')) -or
                (Test-Path -LiteralPath (Join-Path $candidateRuntime 'agent_revision.json')) -or
                (Test-Path -LiteralPath (Join-Path $candidateRuntime 'experience_replay.jsonl'))) {
                Write-Log "Importing persistent AI progress from $candidateRuntime" 'INFO'
                Copy-MissingRuntimeFiles -Source $candidateRuntime -Destination $SharedRuntime
                break
            }
        }
    }

    # Copy packaged seed models/corrections only when the shared store does not already have them.
    if (Test-Path -LiteralPath $localRuntime) {
        $item = Get-Item -LiteralPath $localRuntime -Force
        if (-not ($item.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
            Copy-MissingRuntimeFiles -Source $localRuntime -Destination $SharedRuntime
            Remove-Item -LiteralPath $localRuntime -Recurse -Force
        }
    }
    if (-not (Test-Path -LiteralPath $localRuntime)) {
        New-Item -ItemType Junction -Path $localRuntime -Target $SharedRuntime | Out-Null
    }
    Write-Log "Persistent AI runtime: $SharedRuntime" 'OK'
}

function Test-VenvHealth {
    if (-not (Test-Path -LiteralPath $VenvPython)) {
        return $false
    }
    try {
        & $VenvPython $Validator *> $null
        return ($LASTEXITCODE -eq 0)
    } catch {
        return $false
    }
}
function Install-PythonDependencies {
    param([Parameter(Mandatory = $true)][string]$SystemPython)

    if (Test-Path -LiteralPath $VenvPython) {
        try {
            & $VenvPython --version 2>$null
            if ($LASTEXITCODE -ne 0) {
                throw 'Broken virtual environment'
            }
        } catch {
            Write-Log 'The existing Python environment is damaged. Recreating it...' 'WARN'
            Remove-Item -LiteralPath $VenvDir -Recurse -Force
        }
    }

    if (-not (Test-Path -LiteralPath $VenvPython)) {
        Write-Log 'Creating an isolated Python environment...'
        & $SystemPython -m venv $VenvDir
        if ($LASTEXITCODE -ne 0) {
            throw "Could not create the virtual environment. Exit code: $LASTEXITCODE"
        }
    }

    Write-Log 'Updating the installer components...'
    & $VenvPython -m pip install --upgrade pip setuptools wheel
    if ($LASTEXITCODE -ne 0) {
        throw "pip update failed. Exit code: $LASTEXITCODE"
    }

    Write-Log 'Installing SUPERHOT Sentry AI dependencies. The first run can take several minutes...'
    & $VenvPython -m pip install --prefer-binary -r $Requirements
    if ($LASTEXITCODE -ne 0) {
        throw "Dependency installation failed. Exit code: $LASTEXITCODE"
    }

    Write-Log 'Checking installed components...'
    & $VenvPython $Validator
    if ($LASTEXITCODE -ne 0) {
        throw "Installation validation failed. Exit code: $LASTEXITCODE"
    }

    Set-Content -LiteralPath $MarkerPath -Value (Get-Date -Format 'o') -Encoding UTF8
    Write-Log 'Python components are ready.' 'OK'
}

function Find-Tesseract {
    $paths = @(
        (Join-Path $env:ProgramFiles 'Tesseract-OCR\tesseract.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Tesseract-OCR\tesseract.exe'),
        (Join-Path ${env:ProgramFiles(x86)} 'Tesseract-OCR\tesseract.exe')
    )
    foreach ($path in $paths) {
        if ($path -and (Test-Path -LiteralPath $path)) {
            return $path
        }
    }
    $command = Get-Command tesseract.exe -ErrorAction SilentlyContinue
    if ($command) {
        return $command.Source
    }
    return $null
}

function Install-TesseractIfPossible {
    if (Find-Tesseract) {
        Write-Log 'Tesseract OCR is already installed.' 'OK'
        return
    }

    if (-not (Test-Command 'winget.exe')) {
        Write-Log 'Tesseract OCR was not installed because winget is unavailable. The bot will use its visual kill counter.' 'WARN'
        return
    }

    Write-Log 'Installing Tesseract OCR for reading the in-game kill number...'
    & winget.exe install --id UB-Mannheim.TesseractOCR --exact --silent --accept-package-agreements --accept-source-agreements --disable-interactivity
    if ($LASTEXITCODE -eq 0) {
        Write-Log 'Tesseract OCR installation completed.' 'OK'
    } else {
        Write-Log "Tesseract OCR installation was skipped or failed with code $LASTEXITCODE. The bot can still run." 'WARN'
    }
}

function Start-Bot {
    if (-not (Test-Path -LiteralPath $VenvPythonw)) {
        throw 'pythonw.exe is missing from the virtual environment.'
    }
    Write-Log 'Starting SUPERHOT Sentry AI 5.3.0...' 'OK'
    Start-Process -FilePath $VenvPythonw -ArgumentList @('main.py') -WorkingDirectory $Root
}

try {
    Set-Content -LiteralPath $LogPath -Value "SUPERHOT Sentry AI automatic setup`r`n" -Encoding UTF8
    Write-Log "Working folder: $Root"
    Write-Log "Short dependency folder: $VenvDir"
    New-Item -ItemType Directory -Path $RuntimeRoot -Force | Out-Null
    Initialize-PersistentRuntime

    if (-not [Environment]::Is64BitOperatingSystem) {
        throw 'A 64-bit version of Windows is required.'
    }

    $markerExists = (Test-Path -LiteralPath $MarkerPath)
    if (-not $markerExists) {
        $markerExists = @($LegacyMarkerPaths | Where-Object { Test-Path -LiteralPath $_ }).Count -gt 0
    }
    $healthy = $markerExists -and (Test-VenvHealth)
    if ($healthy) {
        Set-Content -LiteralPath $MarkerPath -Value (Get-Date -Format 'o') -Encoding UTF8
        Write-Log 'The bot is already installed. Skipping setup.' 'OK'
        Start-Bot
        exit 0
    }

    $python = Get-PythonExecutable
    if (-not $python) {
        Install-Python
        Start-Sleep -Seconds 2
        $python = Get-PythonExecutable
    }
    if (-not $python) {
        throw 'Python was installed, but its executable could not be found. Restart Windows and run START_BOT.bat again.'
    }

    Write-Log "Using Python: $python"
    Install-PythonDependencies -SystemPython $python
    Install-TesseractIfPossible
    Start-Bot
    exit 0
}
catch {
    Write-Log $_.Exception.Message 'ERROR'
    Write-Log 'Setup stopped. See the messages above and install_log.txt.' 'ERROR'
    exit 1
}
