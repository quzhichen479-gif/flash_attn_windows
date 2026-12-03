# Build the pinned FlashAttention patch series on Windows x64.
[CmdletBinding()]
param(
    [string]$PythonExe = 'python',
    [string]$SourceDir,
    [string]$HeadDims = '32;64;96;128;160;192;256',
    [string]$CudaArchs = '120',
    [string]$TorchArchList,
    [string]$LocalVersion,
    [ValidateRange(1, 128)][int]$MaxJobs = 3,
    [ValidateRange(1, 128)][int]$NvccThreads = 1,
    [switch]$NoPtx,
    [string]$OutputDir,
    [switch]$VerifyOnly,
    [switch]$PreflightOnly
)
$ErrorActionPreference = 'Stop'
$python = Get-Command $PythonExe -CommandType Application | Select-Object -First 1
$helper = Join-Path $PSScriptRoot 'build_win_sm120.py'
$cli = @("--head-dims=$HeadDims", "--cuda-archs=$CudaArchs",
         "--max-jobs=$MaxJobs", "--nvcc-threads=$NvccThreads")
if ($SourceDir) { $cli += "--source-dir=$SourceDir" }
if ($TorchArchList) { $cli += "--torch-arch-list=$TorchArchList" }
if ($LocalVersion) { $cli += "--local-version=$LocalVersion" }
if ($OutputDir) { $cli += "--output-dir=$OutputDir" }
if ($NoPtx) { $cli += '--no-ptx' }
if ($VerifyOnly) { $cli += '--verify-only' }
if ($PreflightOnly) { $cli += '--preflight-only' }
& $python.Source -I $helper @cli
if ($LASTEXITCODE -ne 0) { throw "FlashAttention verification or build failed (exit $LASTEXITCODE)." }
