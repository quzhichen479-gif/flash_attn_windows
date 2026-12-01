<#
.SYNOPSIS
    一键构建 FlashAttention v2.7.3 Windows sm_120 优化版 wheel。
.DESCRIPTION
    支持两种构建模式：
      -HeadDims "32;64;96;128;160;192;256"（默认完整版，支持 head_dim <= 256）
      -HeadDims "32"（轻量 YOLOv13 版，支持 head_dim <= 32，体积更小、编译更快）
.EXAMPLE
    .\build_win_sm120.ps1 -PythonExe "C:\Users\12160\miniconda3\envs\yolov13_env\python.exe"
    .\build_win_sm120.ps1 -PythonExe "C:\Users\12160\miniconda3\envs\yolov13_env\python.exe" -HeadDims "32" -LocalVersion "cu130.torch2.11.sm120.yolo32opt"
#>
param(
    [string]$PythonExe = "python",
    [string]$SourceDir = "",
    [string]$HeadDims = "32;64;96;128;160;192;256",
    [string]$CudaArchs = "120",
    [string]$TorchArchList = "12.0",
    [string]$LocalVersion = "cu130.torch2.11.sm120.opt",
    [int]$MaxJobs = 4,
    [int]$NvccThreads = 1,
    [switch]$NoPtx
)

$ErrorActionPreference = "Stop"
$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$patchFile = Join-Path $scriptDir "flash-attn-v2.7.3-win-sm120-opt.patch"
if (-not (Test-Path $patchFile)) {
    throw "未找到补丁文件：$patchFile"
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) {
    throw "未找到 vswhere.exe，请确认已安装 Visual Studio 2022 Build Tools。"
}
$vsPath = (& $vswhere -all -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1).Trim()
if (-not $vsPath) {
    throw "未找到 Visual Studio x64 C++ 构建工具。"
}
$vcvars = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $vcvars)) {
    throw "未找到 vcvars64.bat：$vcvars"
}

if (-not $SourceDir) {
    $SourceDir = Join-Path $scriptDir "flash-attention-src"
    if (-not (Test-Path (Join-Path $SourceDir "setup.py"))) {
        Write-Host "克隆 FlashAttention v2.7.3 源码与 CUTLASS 子模块..."
        git clone --depth 1 --branch v2.7.3 --recurse-submodules=csrc/cutlass --shallow-submodules https://github.com/Dao-AILab/flash-attention.git $SourceDir
        if ($LASTEXITCODE -ne 0) { throw "FlashAttention 源码克隆失败" }
    }
    Write-Host "应用优化补丁：$patchFile"
    git -C $SourceDir apply --check $patchFile 2>$null
    if ($LASTEXITCODE -eq 0) {
        git -C $SourceDir apply $patchFile
        if ($LASTEXITCODE -ne 0) { throw "补丁应用失败" }
    } else {
        Write-Host "补丁似乎已应用或工作区有修改，跳过 git apply。"
    }
}

$pyFull = (Get-Command $PythonExe -ErrorAction Stop).Source
$pyDir = Split-Path -Parent $pyFull
$pyScripts = Join-Path $pyDir "Scripts"
$env:PATH = "$pyDir;$pyScripts;$env:PATH"
$env:DISTUTILS_USE_SDK = "1"
$env:FLASH_ATTENTION_FORCE_BUILD = "TRUE"
$env:FLASH_ATTN_CUDA_ARCHS = $CudaArchs
$env:TORCH_CUDA_ARCH_LIST = $TorchArchList
$env:FLASH_ATTN_HEAD_DIMS = $HeadDims
$env:FLASH_ATTN_INCLUDE_PTX = if ($NoPtx) { "0" } else { "1" }
$env:FLASH_ATTN_LOCAL_VERSION = $LocalVersion
$env:MAX_JOBS = "$MaxJobs"
$env:NVCC_THREADS = "$NvccThreads"

Write-Host "开始构建 wheel: HeadDims=$HeadDims, LocalVersion=$LocalVersion, MaxJobs=$MaxJobs"
cmd.exe /c "`"$vcvars`" >nul && cd /d `"$SourceDir`" && `"$pyFull`" -u setup.py bdist_wheel --dist-dir dist"
if ($LASTEXITCODE -ne 0) {
    throw "wheel 构建失败，退出码：$LASTEXITCODE"
}
Write-Host "构建完成！产物位于：$(Join-Path $SourceDir 'dist')"
