[CmdletBinding()]
param(
    [ValidateRange(1, 61)] [int]$Workers = 8,
    [string]$Resume,
    [switch]$DryRun
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$pythonExecutable = Join-Path $repositoryRoot '.venv\python.exe'
$runner = Join-Path $PSScriptRoot 'run_mappo_experiments.py'
$runnerArguments = @('-u', $runner)
if ($PSBoundParameters.ContainsKey('Workers')) { $runnerArguments += @('--workers', "$Workers") }
if ($Resume) { $runnerArguments += @('--resume', $Resume) }
if ($DryRun) { $runnerArguments += '--dry-run' }
& $pythonExecutable @runnerArguments
if ($LASTEXITCODE -ne 0) {
    throw "Experiment suite stopped with exit code $LASTEXITCODE. See the printed suite directory and logs."
}
