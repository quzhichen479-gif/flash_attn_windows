# Build opt2 from the pinned FlashAttention and CUTLASS sources on Windows x64.
[CmdletBinding()]
param(
    [string]$PythonExe = 'python',
    [string]$SourceDir = (Join-Path $PSScriptRoot 'flash-attention-src'),
    [string]$HeadDims = '32;64;96;128;160;192;256',
    [string]$CudaArchs = '120',
    [string]$TorchArchList = '12.0',
    [string]$LocalVersion,
    [ValidateRange(1, 128)][int]$MaxJobs = 3,
    [ValidateRange(1, 128)][int]$NvccThreads = 1,
    [switch]$NoPtx
)

$ErrorActionPreference = 'Stop'
$upstream = '89c5a7dd4e6a8644575bd0c04a286f48c42763ec'
$cutlass = 'c506e16788cb08416a4a57e11a9067beeee29420'
$patches = @(
    (Join-Path $PSScriptRoot 'flash-attn-v2.7.3-win-sm120-opt.patch')
    (Join-Path $PSScriptRoot 'flash-attn-sm120-opt1-to-opt2.patch')
)
$python = (Get-Command $PythonExe -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$validDims = @(32, 64, 96, 128, 160, 192, 256)
$dims = @($HeadDims -split '[;,]' | ForEach-Object { [int]$_.Trim() } | Sort-Object -Unique)
$archs = @($CudaArchs -split '[;,]' | ForEach-Object { [int]$_.Trim() } | Sort-Object -Unique)
if (@($dims | Where-Object { $_ -notin $validDims }).Count) { throw "Unsupported head dimensions: $HeadDims" }
if (@($archs | Where-Object { $_ -notin @(80, 90, 100, 120) }).Count) { throw "Unsupported CUDA architectures: $CudaArchs" }
if (!$LocalVersion) {
    $flavor = if ($dims.Count -eq $validDims.Count) { 'opt2' } elseif (($dims -join '.') -eq '32') {
        'yolo32opt2'
    } else { 'hdim' + ($dims -join '.') + '.opt2' }
    $torchBuild = & $python -c 'import torch; print("cu" + torch.version.cuda.replace(".", "") + ".torch" + ".".join(torch.__version__.split(".")[:2]))'
    if ($LASTEXITCODE -ne 0) { throw 'A CUDA build of PyTorch is required.' }
    $LocalVersion = "$torchBuild.sm$($archs -join '.').$flavor"
    if ($NoPtx) { $LocalVersion += '.noptx' }
}
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (!(Test-Path -LiteralPath $vswhere)) { throw 'Visual Studio Build Tools with x64 C++ tools are required.' }
$vs = & $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (!$vs) { throw 'No Visual Studio installation with the x64 C++ tools was found.' }

if (!(Test-Path -LiteralPath $SourceDir)) {
    git clone --config core.autocrlf=false --depth 1 --branch v2.7.3 --recurse-submodules=csrc/cutlass --shallow-submodules https://github.com/Dao-AILab/flash-attention.git $SourceDir
    if ($LASTEXITCODE -ne 0) { throw 'Cloning FlashAttention failed.' }
}
$SourceDir = (Resolve-Path -LiteralPath $SourceDir).Path
git -C $SourceDir merge-base --is-ancestor $upstream HEAD
if ($LASTEXITCODE -ne 0) { throw "Expected a checkout based on FlashAttention $upstream." }
$cutlassDir = Join-Path $SourceDir 'csrc/cutlass'
if (!(Test-Path -LiteralPath (Join-Path $cutlassDir 'include/cutlass/cutlass.h'))) {
    git -C $SourceDir submodule update --init --depth 1 -- csrc/cutlass
    if ($LASTEXITCODE -ne 0) { throw 'Fetching the pinned CUTLASS submodule failed.' }
}
if ((git -C $cutlassDir rev-parse HEAD) -ne $cutlass) { throw "Expected CUTLASS $cutlass." }

# Each patch records the before/after Git blob IDs. Recognize the whole patch set
# before touching the checkout, including a retry after only the first patch.
$expected = @{}
for ($i = 0; $i -lt $patches.Count; $i++) {
    foreach ($line in Get-Content -LiteralPath $patches[$i]) {
        if ($line -match '^diff --git a/(\S+) b/\1$') { $file = $Matches[1] }
        if ($line -match '^index ([0-9a-f]+)\.\.([0-9a-f]+)(?: |$)') {
            $before, $after = $Matches[1], $Matches[2]
            if (!$expected.ContainsKey($file)) { $expected[$file] = @($before, $before, $before) }
            for ($j = $i + 1; $j -le $patches.Count; $j++) { $expected[$file][$j] = $after }
        }
    }
}
$states = @(0, 1, 2)
foreach ($file in $expected.Keys) {
    if (Test-Path -LiteralPath (Join-Path $SourceDir $file) -PathType Leaf) {
        $hash = git -C $SourceDir -c core.autocrlf=true -c core.safecrlf=false hash-object "--path=$file" -- $file
        if ($LASTEXITCODE -ne 0) { throw "Could not hash $file." }
    } else { $hash = '0' * 40 }
    $states = @($states | Where-Object { $hash.StartsWith($expected[$file][$_]) })
    if (!$states.Count) { throw "Source contents differ from the pinned patch states at $file." }
}
for ($i = $states[-1]; $i -lt $patches.Count; $i++) {
    git -C $SourceDir apply --whitespace=nowarn $patches[$i]
    if ($LASTEXITCODE -ne 0) { throw "Failed to apply $($patches[$i])." }
}

# Keep the Visual Studio and CUDA environment local to the build process.
$build = {
    param($vsPath, $py, $source, $version, $dimensions, $architectures, $torchArch, $ptx, $jobs, $threads)
    $ErrorActionPreference = 'Stop'
    Import-Module (Join-Path $vsPath 'Common7/Tools/Microsoft.VisualStudio.DevShell.dll')
    Enter-VsDevShell -VsInstallPath $vsPath -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64'
    $pyDir = Split-Path -Parent $py
    $env:PATH = "$pyDir;$pyDir\Scripts;$env:PATH"
    $env:DISTUTILS_USE_SDK = '1'
    $env:FLASH_ATTENTION_FORCE_BUILD = 'TRUE'
    $env:FLASH_ATTN_CUDA_ARCHS = $architectures
    $env:TORCH_CUDA_ARCH_LIST = $torchArch
    $env:FLASH_ATTN_HEAD_DIMS = $dimensions
    $env:FLASH_ATTN_INCLUDE_PTX = $ptx
    $env:FLASH_ATTN_LOCAL_VERSION = $version
    $env:MAX_JOBS = $jobs
    $env:NVCC_THREADS = $threads
    Set-Location -LiteralPath $source
    # Re-evaluate the host dispatch macros when changing flavor in the same
    # checkout. Ninja can reuse CUDA objects whose flags and inputs still match.
    & $py -u setup.py build_ext --force bdist_wheel --dist-dir dist
    exit $LASTEXITCODE
}
$ptx = if ($NoPtx) { '0' } else { '1' }
Write-Host "Building flash_attn+$LocalVersion ($($dims -join ', '))"
$shell = (Get-Process -Id $PID).Path
& $shell -NoProfile -NonInteractive -Command $build -Args $vs,$python,$SourceDir,$LocalVersion,($dims -join ';'),($archs -join ';'),$TorchArchList,$ptx,$MaxJobs,$NvccThreads
if ($LASTEXITCODE -ne 0) { throw "Wheel build failed (exit $LASTEXITCODE)." }
Write-Host "Wheel directory: $(Join-Path $SourceDir 'dist')"
