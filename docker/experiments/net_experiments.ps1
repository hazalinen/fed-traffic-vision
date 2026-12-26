param(
    [Parameter(Mandatory = $true)]
    [ValidateSet('baseline', 'delay100', 'delay300', 'rate20', 'rate5', 'lossy', 'straggler')]
    [string]$Scenario,

    # Real training settings (YOLO11l, 800 px, full client data). Round time does not change from round
    # to round, so 5 rounds give 4 timed rounds (round 1 includes warm-up) for a mean and spread per scenario.
    [ValidateRange(2, 10)]
    [int]$Rounds = 5,

    # 16 on GPUs with >= 20 GB, 8 on 12-16 GB, 4 on 8 GB.
    [ValidateSet(4, 8, 16)]
    [int]$Batch = 16,

    [ValidateRange(1800, 43200)]
    [int]$TimeoutSeconds = 21600
)

$ErrorActionPreference = 'Stop'
$clients = @('ua_detrac', 'mio_tcd', 'coco2017', 'visdrone2019')
$repoRoot = [System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..'))
$resultsRoot = [System.IO.Path]::GetFullPath((Join-Path $repoRoot 'runs\fl'))
$resultDir = [System.IO.Path]::GetFullPath((Join-Path $resultsRoot "net_$Scenario"))

if (-not $resultDir.StartsWith($resultsRoot, [System.StringComparison]::OrdinalIgnoreCase)) {
    throw "Refusing to write outside the experiment results directory: $resultDir"
}

$targets = @()
$netemArgs = @()
switch ($Scenario) {
    'baseline'  { $targets = @() }
    'delay100'  { $targets = $clients; $netemArgs = @('delay', '100ms', '20ms') }
    'delay300'  { $targets = $clients; $netemArgs = @('delay', '300ms', '50ms') }
    'rate20'    { $targets = $clients; $netemArgs = @('rate', '20mbit') }
    'rate5'     { $targets = $clients; $netemArgs = @('rate', '5mbit') }
    'lossy'     { $targets = $clients; $netemArgs = @('delay', '100ms', 'loss', '2%') }
    'straggler' { $targets = @('visdrone2019'); $netemArgs = @('delay', '500ms', 'rate', '2mbit') }
}

if (Test-Path -LiteralPath $resultDir) {
    Remove-Item -LiteralPath $resultDir -Recurse -Force
}
New-Item -ItemType Directory -Path $resultDir -Force | Out-Null
Set-Location $repoRoot

function Invoke-DockerCapture {
    param([Parameter(Mandatory = $true)][string[]]$DockerArgs)
    $previousErrorActionPreference = $ErrorActionPreference
    try {
        # Windows PowerShell 5.1 turns native stderr lines into ErrorRecords.
        # Compose commands such as `cp` write normal progress there, so capture
        # them without allowing a successful command to terminate the script.
        $ErrorActionPreference = 'Continue'
        $output = & docker @DockerArgs 2>&1
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previousErrorActionPreference
    }
    return [pscustomobject]@{
        ExitCode = $code
        Text = (($output | ForEach-Object { $_.ToString() }) -join [Environment]::NewLine)
    }
}

function Save-DockerOutput {
    param(
        [Parameter(Mandatory = $true)][string[]]$DockerArgs,
        [Parameter(Mandatory = $true)][string]$Path
    )
    $result = Invoke-DockerCapture -DockerArgs $DockerArgs
    $result.Text | Set-Content -LiteralPath $Path -Encoding UTF8
    if ($result.ExitCode -ne 0) {
        throw "docker $($DockerArgs -join ' ') failed with exit code $($result.ExitCode). Output saved to $Path`n$($result.Text)"
    }
    return $result.Text
}

function Get-QdiscText {
    param([Parameter(Mandatory = $true)][string]$Client)
    $result = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', $Client, 'tc', 'qdisc', 'show', 'dev', 'eth0')
    if ($result.ExitCode -ne 0) {
        throw "Could not inspect qdisc for $Client (exit $($result.ExitCode)): $($result.Text)"
    }
    return $result.Text
}

function Save-QdiscSet {
    param([Parameter(Mandatory = $true)][string]$Phase)
    foreach ($client in $clients) {
        $path = Join-Path $resultDir "$Phase-$client-qdisc.txt"
        $result = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', $client, 'tc', 'qdisc', 'show', 'dev', 'eth0')
        $text = $result.Text
        $text | Set-Content -LiteralPath $path -Encoding UTF8
        if ($result.ExitCode -ne 0) {
            throw "Could not inspect qdisc for $client (exit $($result.ExitCode)); output saved to $path`: $text"
        }
        Write-Host "[$Phase][$client] $text"
    }
}

function Remove-NetemRules {
    $failures = @()
    foreach ($client in $clients) {
        try {
            $current = Get-QdiscText -Client $client
            if ($current -match 'qdisc\s+netem\b') {
                $delete = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', $client, 'tc', 'qdisc', 'del', 'dev', 'eth0', 'root')
                $delete.Text | Set-Content -LiteralPath (Join-Path $resultDir "cleanup-$client.log") -Encoding UTF8
                if ($delete.ExitCode -ne 0) {
                    throw "tc qdisc del failed (exit $($delete.ExitCode)): $($delete.Text)"
                }
            }
        }
        catch {
            $failures += "$client`: $($_.Exception.Message)"
        }
    }
    return $failures
}

function Get-FlowerRuns {
    param([Parameter(Mandatory = $true)][string]$OutputPath)
    $result = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'flwr', 'ls', '--format', 'json')
    $result.Text | Set-Content -LiteralPath $OutputPath -Encoding UTF8
    if ($result.ExitCode -ne 0) { throw "flwr ls failed (exit $($result.ExitCode)): $($result.Text)" }
    try { $listing = $result.Text | ConvertFrom-Json }
    catch { throw "Could not parse flwr ls JSON; raw output saved to $OutputPath`n$($result.Text)" }
    $runsProperty = $listing.PSObject.Properties['runs']
    if ($null -eq $runsProperty) { throw "flwr ls JSON has no 'runs' field; raw output saved to $OutputPath" }

    foreach ($run in @($listing.runs)) {
        if ($null -eq $run) { continue }
        $idProperty = $run.PSObject.Properties['run_id']
        if ($null -eq $idProperty) { $idProperty = $run.PSObject.Properties['runId'] }
        if ($null -eq $idProperty) { $idProperty = $run.PSObject.Properties['run-id'] }
        $statusProperty = $run.PSObject.Properties['status']
        if ($null -eq $idProperty -or $null -eq $statusProperty) {
            throw "flwr ls returned a run without run_id/status; raw output saved to $OutputPath"
        }
        [pscustomobject]@{
            RunId = [string]$idProperty.Value
            Status = ([string]$statusProperty.Value).ToLowerInvariant()
        }
    }
}

function Get-ActiveFlowerRuns {
    param([Parameter(Mandatory = $true)][string]$OutputPath)
    @(Get-FlowerRuns -OutputPath $OutputPath) | Where-Object { $_.Status -in @('pending', 'starting', 'running') }
}

function Wait-ForNoActiveFlowerRuns {
    param([Parameter(Mandatory = $true)][string]$Name)
    for ($attempt = 0; $attempt -lt 12; $attempt++) {
        $active = @(Get-ActiveFlowerRuns -OutputPath (Join-Path $resultDir "$Name-$attempt.json"))
        if ($active.Count -eq 0) { return }
        Start-Sleep -Seconds 5
    }
    throw "Active Flower runs remain after waiting. See $resultDir\$Name-*.json"
}

function Recover-TimedOutFlowerRun {
    $active = @()
    $listFailed = $false
    try { $active = @(Get-ActiveFlowerRuns -OutputPath (Join-Path $resultDir 'flower-runs-timeout-before-stop.json')) }
    catch {
        $_.Exception.Message | Set-Content -LiteralPath (Join-Path $resultDir 'flower-timeout-list-error.log') -Encoding UTF8
        $listFailed = $true
    }

    if (-not $listFailed) {
        foreach ($run in $active) {
            $stopResult = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'flwr', 'stop', $run.RunId)
            $stopResult.Text | Set-Content -LiteralPath (Join-Path $resultDir "flower-stop-$($run.RunId).log") -Encoding UTF8
            "exit_code=$($stopResult.ExitCode)" | Add-Content -LiteralPath (Join-Path $resultDir "flower-stop-$($run.RunId).log") -Encoding UTF8
        }
        try {
            Wait-ForNoActiveFlowerRuns -Name 'flower-runs-after-stop'
            return
        }
        catch {
            $_.Exception.Message | Set-Content -LiteralPath (Join-Path $resultDir 'flower-stop-verification-error.log') -Encoding UTF8
        }
    }

    $restart = Invoke-DockerCapture -DockerArgs @('compose', 'restart')
    $restart.Text | Set-Content -LiteralPath (Join-Path $resultDir 'flower-timeout-compose-restart.log') -Encoding UTF8
    "exit_code=$($restart.ExitCode)" | Add-Content -LiteralPath (Join-Path $resultDir 'flower-timeout-compose-restart.log') -Encoding UTF8
    if ($restart.ExitCode -ne 0) { throw "docker compose restart failed while recovering timed-out Flower run: $($restart.Text)" }
    Wait-ForNoActiveFlowerRuns -Name 'flower-runs-after-restart'
}

$runSucceeded = $false
$cleanupFailures = @()
try {
    $ipLinks = Save-DockerOutput -DockerArgs @('compose', 'exec', '-T', 'ua_detrac', 'ip', 'link') -Path (Join-Path $resultDir 'ua_detrac-ip-link.txt')
    if ($ipLinks -notmatch '(?m)^\s*\d+:\s+eth0(?:@[^:]+)?:') {
        throw "Expected eth0 was not found on ua_detrac. See ua_detrac-ip-link.txt."
    }

    $psResult = Invoke-DockerCapture -DockerArgs @('compose', 'ps', '--status', 'running', '--services')
    $psResult.Text | Set-Content -LiteralPath (Join-Path $resultDir 'compose-services-before.txt') -Encoding UTF8
    if ($psResult.ExitCode -ne 0) { throw "docker compose ps failed: $($psResult.Text)" }
    foreach ($service in @('server') + $clients) {
        if ($psResult.Text -notmatch "(?m)^$([regex]::Escape($service))\s*$") {
            throw "Required Compose service '$service' is not running."
        }
    }

    $configCheck = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'sh', '-c', 'test -s /root/.flwr/config.toml')
    if ($configCheck.ExitCode -ne 0) {
        $configText = "[superlink]`ndefault = `"fedtraffic`"`n`n[superlink.fedtraffic]`naddress = `"127.0.0.1:8000`"`ninsecure = true`n"
        $encoded = [Convert]::ToBase64String([Text.Encoding]::ASCII.GetBytes($configText))
        $pythonCode = "import base64; from pathlib import Path; p=Path('/root/.flwr/config.toml'); p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(base64.b64decode('$encoded'))"
        $writeConfig = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'python', '-c', $pythonCode)
        $writeConfig.Text | Set-Content -LiteralPath (Join-Path $resultDir 'flower-config-write.log') -Encoding UTF8
        if ($writeConfig.ExitCode -ne 0) { throw "Could not create Flower CLI config: $($writeConfig.Text)" }
    }

    $configCheck = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'sh', '-c', 'test -s /root/.flwr/config.toml')
    if ($configCheck.ExitCode -ne 0) { throw 'Flower CLI config is missing or empty.' }

    $activeRuns = @(Get-ActiveFlowerRuns -OutputPath (Join-Path $resultDir 'previous-flower-runs.json'))
    if ($activeRuns.Count -gt 0) {
        $activeDescription = ($activeRuns | ForEach-Object { "$($_.RunId):$($_.Status)" }) -join ', '
        throw "A previous Flower run is still active; refusing to overlap runs: $activeDescription"
    }

    Save-QdiscSet -Phase 'qdisc-before' | Out-Null
    foreach ($client in $clients) {
        $current = Get-QdiscText -Client $client
        if ($current -match 'qdisc\s+netem\b') {
            throw "Pre-existing netem rule found on $client. See qdisc-before-$client-qdisc.txt; refusing to contaminate this scenario."
        }
    }

    foreach ($client in $targets) {
        $applyArgs = @('compose', 'exec', '-T', $client, 'tc', 'qdisc', 'add', 'dev', 'eth0', 'root', 'netem') + $netemArgs
        $apply = Invoke-DockerCapture -DockerArgs $applyArgs
        $apply.Text | Set-Content -LiteralPath (Join-Path $resultDir "apply-$client.log") -Encoding UTF8
        if ($apply.ExitCode -ne 0) { throw "Could not apply netem rule on ${client}: $($apply.Text)" }
    }
    Save-QdiscSet -Phase 'qdisc-active' | Out-Null

    $removeOldCsv = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'rm', '-f', '/runs/fl/fedavg/rounds.csv')
    $removeOldCsv.Text | Set-Content -LiteralPath (Join-Path $resultDir 'remove-old-rounds-csv.log') -Encoding UTF8
    if ($removeOldCsv.ExitCode -ne 0) { throw "Could not remove stale rounds.csv: $($removeOldCsv.Text)" }
    $staleCheck = Invoke-DockerCapture -DockerArgs @('compose', 'exec', '-T', 'server', 'sh', '-c', 'test ! -e /runs/fl/fedavg/rounds.csv')
    if ($staleCheck.ExitCode -ne 0) { throw 'A previous rounds.csv is still present; refusing to use a stale result.' }

    $dockerPath = (Get-Command docker -ErrorAction Stop).Source
    $stdoutPath = Join-Path $resultDir 'flower-run.stdout.log'
    $stderrPath = Join-Path $resultDir 'flower-run.stderr.log'
    $runLogPath = Join-Path $resultDir 'flower-run.log'
    $process = Start-Process -FilePath $dockerPath -ArgumentList "compose exec -T server flwr run src/federated fedtraffic --stream --run-config `"num-server-rounds=$Rounds batch=$Batch`"" -PassThru -NoNewWindow -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
    if (-not $process.WaitForExit($TimeoutSeconds * 1000)) {
        $process.Kill()
        $process.WaitForExit()
        $process.Refresh()
        $timedOutText = @()
        if (Test-Path $stdoutPath) { $timedOutText += Get-Content -LiteralPath $stdoutPath }
        if (Test-Path $stderrPath) { $timedOutText += Get-Content -LiteralPath $stderrPath }
        $timedOutText | Set-Content -LiteralPath $runLogPath -Encoding UTF8
        Recover-TimedOutFlowerRun
        throw "Flower run exceeded timeout of $TimeoutSeconds seconds. See $stdoutPath and $stderrPath."
    }
    $process.Refresh()
    $processExitCode = $process.ExitCode
    "$processExitCode" | Set-Content -LiteralPath (Join-Path $resultDir 'flower-process-exit-code.txt') -Encoding UTF8
    $runText = @()
    if (Test-Path $stdoutPath) { $runText += Get-Content -LiteralPath $stdoutPath }
    if (Test-Path $stderrPath) { $runText += Get-Content -LiteralPath $stderrPath }
    $runText | Set-Content -LiteralPath $runLogPath -Encoding UTF8

    $remoteLogs = Invoke-DockerCapture -DockerArgs @('compose', 'logs', '--no-color', '--timestamps', 'server', 'ua_detrac', 'mio_tcd', 'coco2017', 'visdrone2019')
    $remoteLogs.Text | Set-Content -LiteralPath (Join-Path $resultDir 'compose-training-logs.txt') -Encoding UTF8
    if ($remoteLogs.ExitCode -ne 0) { throw "Could not save service logs: $($remoteLogs.Text)" }

    $copy = Invoke-DockerCapture -DockerArgs @('compose', 'cp', 'server:/runs/fl/fedavg/rounds.csv', (Join-Path $resultDir 'rounds.csv'))
    $copy.Text | Set-Content -LiteralPath (Join-Path $resultDir 'rounds-copy.log') -Encoding UTF8
    if ($copy.ExitCode -ne 0) { throw "Could not copy rounds.csv: $($copy.Text)" }
    if (-not (Test-Path -LiteralPath (Join-Path $resultDir 'rounds.csv'))) { throw 'Copied rounds.csv does not exist.' }

    $rows = Import-Csv -LiteralPath (Join-Path $resultDir 'rounds.csv')
    $last = $rows | Where-Object { $_.round -eq "$Rounds" } | Select-Object -First 1
    if ($null -eq $last) { throw "Copied rounds.csv does not contain round=$Rounds; scenario is unsuccessful." }
    $later = @($rows | Where-Object { [int]$_.round -ge 2 })
    $meanSeconds = ($later | Measure-Object -Property round_seconds -Average).Average
    $summary = @(
        "scenario=$Scenario"
        "rounds=$Rounds"
        "batch=$Batch"
        "round_seconds=" + (($rows | Where-Object { [int]$_.round -ge 1 } | ForEach-Object { $_.round_seconds }) -join ',')
        "mean_round_seconds_from_round2=$([math]::Round($meanSeconds, 1))"
        "comm_mb_round=$($last.comm_mb_round)"
        "last_map50=$($last.map50)"
    )
    $summary | Set-Content -LiteralPath (Join-Path $resultDir 'summary.txt') -Encoding UTF8
    $runSucceeded = $true
}
finally {
    $cleanupFailures = Remove-NetemRules
    try { Save-QdiscSet -Phase 'qdisc-after' | Out-Null }
    catch { $cleanupFailures += "Post-cleanup qdisc snapshot failed: $($_.Exception.Message)" }
    foreach ($client in $clients) {
        try {
            $finalQdisc = Get-QdiscText -Client $client
            if ($finalQdisc -match 'qdisc\s+netem\b') { $cleanupFailures += "netem remains on $client`: $finalQdisc" }
        }
        catch { $cleanupFailures += "Final qdisc verification failed for $client`: $($_.Exception.Message)" }
    }
    if ($cleanupFailures.Count -gt 0) {
        $cleanupFailures | Set-Content -LiteralPath (Join-Path $resultDir 'cleanup-errors.log') -Encoding UTF8
        throw "Network cleanup could not be verified. See $(Join-Path $resultDir 'cleanup-errors.log')"
    }
}

if (-not $runSucceeded) { throw "Scenario '$Scenario' did not complete successfully. See $resultDir" }
Write-Host "Scenario '$Scenario' completed. Results: $resultDir"
Get-Content -LiteralPath (Join-Path $resultDir 'summary.txt')
