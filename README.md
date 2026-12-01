# flash_attn_windows

面向 YOLOv13 的 FlashAttention 2.7.3 原生 Windows 构建。wheel 包含 Windows CUDA 扩展 `flash_attn_2_cuda.cp311-win_amd64.pyd`，原版 YOLOv13 可通过 `flash_attn.flash_attn_interface.flash_attn_func` 加载。

## 下载与兼容性

[下载 Windows wheel](./flash_attn-2.7.3+cu130.torch2.11.sm120.yolo32-cp311-cp311-win_amd64.whl) · [源码构建补丁](./flash-attn-v2.7.3-win-yolo32.patch)

| 项目 | 适用环境 |
| --- | --- |
| 系统与 Python | Windows x64，CPython 3.11 |
| PyTorch | `2.11.0+cu130` |
| GPU | NVIDIA `sm_120`，已在 RTX 5070 Ti 上验证 |
| 注意力头维度 | `head_dim=32`，包含 FP16 和 BF16 的前向与反向内核 |

wheel 的 SHA-256 为 `30002068d37c65622f11fb177a67680c9af48dc209d4e60f7a49250bda04ff48`。

## 安装与验证

在已有匹配 PyTorch 的 Python 环境中，进入 wheel 所在目录并运行以下命令。

```powershell
python -m pip install --no-deps ".\flash_attn-2.7.3+cu130.torch2.11.sm120.yolo32-cp311-cp311-win_amd64.whl"
```

运行以下 Python 代码检查原生扩展导入和 GPU 前向。

```python
import torch
from flash_attn.flash_attn_interface import flash_attn_func

assert torch.cuda.get_device_capability() == (12, 0)
q = torch.randn(1, 128, 2, 32, device="cuda", dtype=torch.float16)
out = flash_attn_func(q, q, q)
torch.cuda.synchronize()
assert out.shape == q.shape and torch.isfinite(out).all()
print(out.shape, out.dtype, torch.cuda.get_device_name())
```

使用本地 `yolov13n.pt` 和示例图，在原版 YOLOv13 仓库的根目录验证模型调用。

```python
from ultralytics import YOLO
from ultralytics.nn.modules.block import USE_FLASH_ATTN

assert USE_FLASH_ATTN, "YOLOv13 未加载 FlashAttention"
model = YOLO("yolov13n.pt")
model.predict("ultralytics/assets/bus.jpg", device=0, imgsz=640, save=False)
```

在 RTX 5070 Ti 上，原版 YOLOv13n 对示例图检出了 5 人和 1 辆公交车。Profiler 记录到 `flash_attn::_flash_attn_forward`。独立的 FP16 和 BF16 张量测试也通过了与显式 FP32 注意力参考的前向及梯度对照。

## 从源码重建

构建使用 Visual Studio 2022 Build Tools（MSVC 19.44）、CUDA Toolkit 13.3、Python 3.11 和 PyTorch `2.11.0+cu130`。在 VS 2022 的 x64 Developer PowerShell 中激活目标 Python 环境，确认 `cl`、`nvcc` 和 `ninja` 已在 `PATH` 中，Python 环境中已有 `setuptools`、`wheel` 和 `packaging`。

从本仓库根目录执行以下命令。FlashAttention 固定于 `89c5a7dd4e6a8644575bd0c04a286f48c42763ec`，CUTLASS 由上游子模块固定于 `c506e16788cb08416a4a57e11a9067beeee29420`。 [FlashAttention v2.7.3](https://github.com/Dao-AILab/flash-attention/tree/v2.7.3)

```powershell
$patchFile = (Resolve-Path ".\flash-attn-v2.7.3-win-yolo32.patch").Path
git clone --depth 1 --branch v2.7.3 --recurse-submodules=csrc/cutlass --shallow-submodules https://github.com/Dao-AILab/flash-attention.git flash-attention-src
if ($LASTEXITCODE -ne 0) { throw "FlashAttention 源码克隆失败" }
Set-Location flash-attention-src
git apply $patchFile
if ($LASTEXITCODE -ne 0) { throw "FlashAttention 补丁应用失败" }

$env:DISTUTILS_USE_SDK = "1"
$env:FLASH_ATTENTION_FORCE_BUILD = "TRUE"
$env:FLASH_ATTN_CUDA_ARCHS = "120"
$env:TORCH_CUDA_ARCH_LIST = "12.0"
$env:FLASH_ATTN_LOCAL_VERSION = "cu130.torch2.11.sm120.yolo32"
$env:MAX_JOBS = "1"
$env:NVCC_THREADS = "1"

@'
import runpy
import sys
from torch.utils import cpp_extension

# Preserve version detection with localized MSVC output on Windows.
cpp_extension.SUBPROCESS_DECODE_ARGS = ("utf-8", "replace")
sys.argv = ["setup.py", "bdist_wheel", "--dist-dir", "dist"]
runpy.run_path("setup.py", run_name="__main__")
'@ | python -u -
```

构建产物位于 `flash-attention-src/dist/`。补丁为 CUDA 13.3 启用了 MSVC 标准预处理器，并将编译范围限定在 `head_dim=32`。

## 许可证

本仓库采用 [MIT 许可证](./LICENSE)。wheel 中的 FlashAttention 及补丁涉及的上游源码遵循 FlashAttention 的 [BSD 3-Clause 许可证](./licenses/flash-attention/LICENSE)，上游贡献者名单见 [AUTHORS](./licenses/flash-attention/AUTHORS)。
