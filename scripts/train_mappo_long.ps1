[CmdletBinding()]
param(
    [ValidateRange(1, 2147483647)] [int]$NumTimesteps = 10240000,
    [ValidateRange(0, 2147483647)] [int]$Seed = 1,
    [double]$LearningRate = 0.0003,
    [double]$MinLearningRate = 0.00001,
    [double]$EntropyCoef = 0.001,
    [ValidateSet('constant', 'cosine')] [string]$EntropyCoefSchedule = 'constant',
    [double]$MinEntropyCoef = 0,
    [ValidateRange(1, 2147483647)] [int]$MinibatchSteps = 64,
    [double]$CaptureBonus = 1,
    [ValidateRange(1, 2147483647)] [int]$EvalInterval = 100000,
    [ValidateRange(1, 2147483647)] [int]$CheckpointInterval = 50000,
    [ValidateRange(0, 2147483647)] [int]$TestInterval = 200000,
    [ValidateRange(1, 2147483647)] [int]$TestWorkers = 8,
    [string]$LogDir = 'runs',
    [switch]$NoTest,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$pythonExecutable = Join-Path $repositoryRoot '.venv\python.exe'
if (-not (Test-Path -LiteralPath $pythonExecutable -PathType Leaf)) {
    throw "Python environment not found: $pythonExecutable"
}

# Explicit flags keep this experiment independent of future CLI defaults.
# Format floating-point values for Python regardless of the Windows locale.
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$trainingArguments = @(
    '-u', '-m', 'deep_rl_for_swarms.run_multiagent_mappo',
    '--num-timesteps', "$NumTimesteps", '--seed', "$Seed",
    '--rollout-steps', '2048', '--minibatch-steps', "$MinibatchSteps", '--epochs', '5',
    '--learning-rate-schedule', 'cosine',
    '--learning-rate', $LearningRate.ToString('R', $culture),
    '--min-learning-rate', $MinLearningRate.ToString('R', $culture),
    '--entropy-coef', $EntropyCoef.ToString('R', $culture),
    '--entropy-coef-schedule', $EntropyCoefSchedule,
    '--min-entropy-coef', $MinEntropyCoef.ToString('R', $culture),
    '--capture-bonus', $CaptureBonus.ToString('R', $culture),
    '--replay-mode', 'none',
    '--eval-interval', "$EvalInterval", '--eval-episodes', '20', '--eval-seed', '10000',
    '--checkpoint-interval', "$CheckpointInterval",
    '--test-interval', "$TestInterval", '--test-episodes', '200', '--test-seed', '30000',
    '--test-workers', "$TestWorkers", '--log-dir', $LogDir
)
if ($NoTest) { $trainingArguments += '--no-test' }

Write-Host "Python: $pythonExecutable"
Write-Host ('Arguments: ' + ($trainingArguments -join ' '))
if ($DryRun) { return }

Push-Location -LiteralPath $repositoryRoot
try {
    $logDirectory = Join-Path $repositoryRoot 'logs'
    New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
    $logPath = Join-Path $logDirectory ('mappo_long_{0}.log' -f (Get-Date -Format 'yyyyMMdd_HHmmss_fffffff'))
    Write-Host "Console log: $logPath"
    # Windows PowerShell 5 treats native stderr as ErrorRecords. TensorFlow emits
    # ordinary warnings there; the process exit code determines training success.
    $ErrorActionPreference = 'Continue'
    & $pythonExecutable @trainingArguments 2>&1 | Tee-Object -FilePath $logPath -ErrorAction Stop
    $trainingExitCode = $LASTEXITCODE
    $ErrorActionPreference = 'Stop'
    if ($trainingExitCode -ne 0) {
        throw "MAPPO exited with code $trainingExitCode. See $logPath"
    }
}
finally {
    Pop-Location
}
