param(
    [ValidateSet("web", "streamlit", "both", "all", "cli", "test", "status", "stop")]
    [string]$Mode = "both",
    [switch]$Background,
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$ProjectRoot = $PSScriptRoot
Set-Location $ProjectRoot

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  MASH Agentic Memory System Launcher" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan

function Get-PythonExecutable {
    $venvPython = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        return $venvPython
    }
    $sysPython = Get-Command python -ErrorAction SilentlyContinue
    if ($sysPython) {
        return $sysPython.Source
    }
    throw "Python executable not found (.venv\Scripts\python.exe or system python)."
}

function Test-TcpPort {
    param(
        [string]$HostName = "127.0.0.1",
        [int]$Port
    )
    $client = New-Object System.Net.Sockets.TcpClient
    try {
        $async = $client.BeginConnect($HostName, $Port, $null, $null)
        $connected = $async.AsyncWaitHandle.WaitOne(350, $false)
        if ($connected) {
            $client.EndConnect($async)
            return $true
        }
        return $false
    } catch {
        return $false
    } finally {
        $client.Dispose()
    }
}

function Wait-ForHttpReady {
    param(
        [string]$Url,
        [int]$TimeoutSeconds = 30,
        [System.Diagnostics.Process]$Process = $null
    )
    $deadline = (Get-Date).AddSeconds($TimeoutSeconds)
    while ((Get-Date) -lt $deadline) {
        if ($Process -and $Process.HasExited) {
            return $false
        }
        try {
            $resp = Invoke-WebRequest -Uri $Url -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop
            if ($resp.StatusCode -ge 200 -and $resp.StatusCode -lt 500) {
                return $true
            }
        } catch {
            Start-Sleep -Milliseconds 350
        }
    }
    return $false
}

function Get-ConfiguredMongoUri {
    if ($env:MONGODB_URI) {
        return $env:MONGODB_URI
    }
    $envFile = Join-Path $ProjectRoot ".env"
    if (Test-Path $envFile) {
        foreach ($line in Get-Content $envFile -ErrorAction SilentlyContinue) {
            if ($line -match '^\s*MONGODB_URI\s*=\s*(.+?)\s*$') {
                return $matches[1].Trim('"', "'")
            }
        }
    }
    return "mongodb://localhost:27017/"
}

function Find-MongodExecutable {
    $localMongod = Join-Path $env:LOCALAPPDATA "MASH\mongodb\bin\mongod.exe"
    if (Test-Path $localMongod) {
        return $localMongod
    }
    $cmd = Get-Command mongod -ErrorAction SilentlyContinue
    if ($cmd) {
        return $cmd.Source
    }
    $pfRoots = @(
        "C:\Program Files\MongoDB\Server",
        "C:\Program Files (x86)\MongoDB\Server"
    )
    foreach ($root in $pfRoots) {
        if (Test-Path $root) {
            $found = Get-ChildItem -Path $root -Filter "mongod.exe" -Recurse -ErrorAction SilentlyContinue |
                Sort-Object FullName -Descending |
                Select-Object -First 1
            if ($found) {
                return $found.FullName
            }
        }
    }
    return $null
}

function Ensure-BackendServices {
    if (-not (Test-TcpPort -Port 11434)) {
        $ollamaCmd = Get-Command ollama -ErrorAction SilentlyContinue
        $ollamaExe = if ($ollamaCmd) { $ollamaCmd.Source } else { Join-Path $env:LOCALAPPDATA "Programs\Ollama\ollama.exe" }
        if ($ollamaExe -and (Test-Path $ollamaExe)) {
            Write-Host "[1/4] Starting Ollama service..." -ForegroundColor Yellow
            Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
            $deadline = (Get-Date).AddSeconds(10)
            while ((Get-Date) -lt $deadline -and -not (Test-TcpPort -Port 11434)) {
                Start-Sleep -Milliseconds 300
            }
        } else {
            Write-Host "[WARN] Ollama not detected on port 11434 and 'ollama' was not found." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[1/4] Ollama service ready on port 11434." -ForegroundColor Green
    }

    $mongoUri = Get-ConfiguredMongoUri
    if ($mongoUri -match 'localhost|127\.0\.0\.1') {
        if (-not (Test-TcpPort -Port 27017)) {
            $mongoSvc = Get-Service -Name "MongoDB" -ErrorAction SilentlyContinue
            if ($mongoSvc -and $mongoSvc.Status -ne "Running") {
                Write-Host "[2/4] Starting MongoDB Windows service..." -ForegroundColor Yellow
                try {
                    Start-Service -Name "MongoDB" -ErrorAction Stop
                } catch {
                    Write-Host "[WARN] Could not start Windows service 'MongoDB': $($_.Exception.Message)" -ForegroundColor Yellow
                }
            }
        }

        if (-not (Test-TcpPort -Port 27017)) {
            $mongodExe = Find-MongodExecutable
            if ($mongodExe) {
                $mongoHome = Join-Path $env:LOCALAPPDATA "MASH\mongodb"
                $mongoData = Join-Path $mongoHome "data"
                $mongoLog = Join-Path $mongoHome "mongod.log"
                New-Item -ItemType Directory -Force -Path $mongoHome | Out-Null
                if (-not (Test-Path $mongoData)) {
                    $legacyData = "C:\Program Files\MongoDB\Server\9.0\data"
                    if (Test-Path $legacyData) {
                        Write-Host "[2/4] Initializing local MongoDB data store..." -ForegroundColor Yellow
                        Copy-Item -Path $legacyData -Destination $mongoData -Recurse -Force -ErrorAction SilentlyContinue
                    } else {
                        New-Item -ItemType Directory -Force -Path $mongoData | Out-Null
                    }
                }
                Remove-Item -Path (Join-Path $mongoData "mongod.lock"), (Join-Path $mongoData "WiredTiger.lock") -Force -ErrorAction SilentlyContinue
                Write-Host "[2/4] Starting local MongoDB server..." -ForegroundColor Yellow
                Start-Process -FilePath $mongodExe -ArgumentList "--dbpath", $mongoData, "--logpath", $mongoLog, "--logappend", "--bind_ip", "127.0.0.1", "--port", "27017" -WindowStyle Hidden | Out-Null
                $deadline = (Get-Date).AddSeconds(15)
                while ((Get-Date) -lt $deadline -and -not (Test-TcpPort -Port 27017)) {
                    Start-Sleep -Milliseconds 300
                }
            }
        }

        if (Test-TcpPort -Port 27017) {
            Write-Host "[2/4] MongoDB ready on port 27017." -ForegroundColor Green
        } else {
            Write-Host "[2/4] MongoDB not detected on port 27017; persistent local SQLite store fallback enabled." -ForegroundColor Yellow
        }
    } else {
        Write-Host "[2/4] Remote MongoDB URI configured in .env." -ForegroundColor Green
    }
}

function Open-BrowserWhenReady {
    param(
        [string]$HealthUrl,
        [string]$TargetUrl
    )
    if ($NoBrowser) {
        return
    }
    $cmd = "for (`$i = 0; `$i -lt 60; `$i++) { try { `$r = Invoke-WebRequest -Uri '$HealthUrl' -UseBasicParsing -TimeoutSec 5 -ErrorAction Stop; if (`$r.StatusCode -ge 200 -and `$r.StatusCode -lt 500) { Start-Process '$TargetUrl'; break } } catch {}; Start-Sleep -Milliseconds 400 }"
    $encoded = [Convert]::ToBase64String([System.Text.Encoding]::Unicode.GetBytes($cmd))
    Start-Process -FilePath "powershell.exe" -ArgumentList "-NoProfile", "-WindowStyle", "Hidden", "-EncodedCommand", $encoded | Out-Null
}

function Start-WebServer {
    param(
        [string]$PythonExe,
        [switch]$RunBackground,
        [switch]$SkipBrowser
    )
    if (Test-TcpPort -Port 8000) {
        Write-Host "[3/4] MASH Web Studio already running at http://127.0.0.1:8000" -ForegroundColor Green
        if (-not $NoBrowser -and -not $SkipBrowser) {
            Start-Process "http://127.0.0.1:8000"
        }
        return
    }

    if ($RunBackground) {
        Write-Host "[3/4] Starting MASH Web Studio & REST API (port 8000)..." -ForegroundColor Green
        $proc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000" -WorkingDirectory $ProjectRoot -WindowStyle Minimized -PassThru
        if (Wait-ForHttpReady -Url "http://127.0.0.1:8000/" -TimeoutSeconds 30 -Process $proc) {
            Write-Host "      -> Live at http://127.0.0.1:8000" -ForegroundColor Cyan
            if (-not $NoBrowser -and -not $SkipBrowser) {
                Start-Process "http://127.0.0.1:8000"
            }
        } else {
            throw "MASH Web Studio failed to start on http://127.0.0.1:8000."
        }
    } else {
        Write-Host "[3/4] Starting MASH Web Studio on http://127.0.0.1:8000 ..." -ForegroundColor Green
        if (-not $SkipBrowser) {
            Open-BrowserWhenReady -HealthUrl "http://127.0.0.1:8000/" -TargetUrl "http://127.0.0.1:8000"
        }
        & $PythonExe -m uvicorn api:app --host 127.0.0.1 --port 8000 --reload
    }
}

function Start-StreamlitServer {
    param(
        [string]$PythonExe,
        [switch]$RunBackground,
        [switch]$SkipBrowser
    )
    if (Test-TcpPort -Port 8501) {
        Write-Host "[4/4] Streamlit Dashboard already running at http://localhost:8501" -ForegroundColor Green
        if (-not $NoBrowser -and -not $SkipBrowser) {
            Start-Process "http://localhost:8501"
        }
        return
    }

    if ($RunBackground) {
        Write-Host "[4/4] Starting Streamlit Dashboard (port 8501)..." -ForegroundColor Green
        $proc = Start-Process -FilePath $PythonExe -ArgumentList "-m", "streamlit", "run", "streamlit_app.py", "--server.port", "8501", "--server.headless", "true" -WorkingDirectory $ProjectRoot -WindowStyle Minimized -PassThru
        if (Wait-ForHttpReady -Url "http://localhost:8501" -TimeoutSeconds 30 -Process $proc) {
            Write-Host "      -> Live at http://localhost:8501" -ForegroundColor Cyan
            if (-not $NoBrowser -and -not $SkipBrowser) {
                Start-Process "http://localhost:8501"
            }
        } else {
            throw "Streamlit Dashboard failed to start on http://localhost:8501."
        }
    } else {
        Write-Host "[4/4] Starting Streamlit Dashboard on http://localhost:8501 ..." -ForegroundColor Green
        if (-not $SkipBrowser) {
            Open-BrowserWhenReady -HealthUrl "http://localhost:8501" -TargetUrl "http://localhost:8501"
        }
        & $PythonExe -m streamlit run streamlit_app.py --server.port 8501 --server.headless true
    }
}

function Show-ServiceStatus {
    $ollamaUp = Test-TcpPort -Port 11434
    $mongoUp = Test-TcpPort -Port 27017
    $webUp = Test-TcpPort -Port 8000
    $stUp = Test-TcpPort -Port 8501

    Write-Host ""
    Write-Host "---------------- MASH Service Status ----------------" -ForegroundColor Cyan
    Write-Host ("  Ollama (11434)   : {0}" -f ($(if ($ollamaUp) { "RUNNING" } else { "OFFLINE" }))) -ForegroundColor $(if ($ollamaUp) { "Green" } else { "Yellow" })
    Write-Host ("  MongoDB (27017)  : {0}" -f ($(if ($mongoUp) { "RUNNING" } else { "LOCAL FALLBACK / OFFLINE" }))) -ForegroundColor $(if ($mongoUp) { "Green" } else { "Yellow" })
    Write-Host ("  Web Studio (8000): {0}" -f ($(if ($webUp) { "RUNNING -> http://127.0.0.1:8000" } else { "STOPPED" }))) -ForegroundColor $(if ($webUp) { "Green" } else { "Red" })
    Write-Host ("  Streamlit (8501) : {0}" -f ($(if ($stUp) { "RUNNING -> http://localhost:8501" } else { "STOPPED" }))) -ForegroundColor $(if ($stUp) { "Green" } else { "Red" })
    Write-Host "  Classic UI       : http://localhost:8501/?legacy=true" -ForegroundColor Gray
    Write-Host "  API Docs (OpenAPI): http://127.0.0.1:8000/docs" -ForegroundColor Gray
    Write-Host "  Stop all         : .\run_app.bat stop" -ForegroundColor Gray
    Write-Host "-----------------------------------------------------" -ForegroundColor Cyan
}

function Stop-MashServices {
    $patterns = @(
        "uvicorn.*api:app",
        "streamlit.*streamlit_app\.py",
        "MASH\\mongodb\\bin\\mongod\.exe"
    )
    $stopped = 0
    $procs = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        $cmdLine = [string]$p.CommandLine
        foreach ($pat in $patterns) {
            if ($cmdLine -match $pat) {
                try {
                    Stop-Process -Id $p.ProcessId -Force -ErrorAction Stop
                    Write-Host "Stopped PID $($p.ProcessId): $($p.Name)" -ForegroundColor Yellow
                    $stopped++
                } catch {}
                break
            }
        }
    }
    if ($stopped -eq 0) {
        Write-Host "No MASH background server processes were running." -ForegroundColor Gray
    } else {
        Write-Host "Stopped $stopped MASH service process(es)." -ForegroundColor Green
    }
}

$PythonExe = Get-PythonExecutable

switch ($Mode) {
    "web" {
        Ensure-BackendServices
        Start-WebServer -PythonExe $PythonExe -RunBackground:$Background
    }
    "streamlit" {
        Ensure-BackendServices
        Start-StreamlitServer -PythonExe $PythonExe -RunBackground:$Background
    }
    { $_ -in @("both", "all") } {
        Ensure-BackendServices
        Start-WebServer -PythonExe $PythonExe -RunBackground -SkipBrowser:$NoBrowser
        Start-StreamlitServer -PythonExe $PythonExe -RunBackground -SkipBrowser:$NoBrowser
        Show-ServiceStatus
    }
    "cli" {
        Ensure-BackendServices
        & $PythonExe (Join-Path $ProjectRoot "main.py")
    }
    "test" {
        & $PythonExe (Join-Path $ProjectRoot "verify_deployment.py")
    }
    "status" {
        Show-ServiceStatus
    }
    "stop" {
        Stop-MashServices
    }
}
