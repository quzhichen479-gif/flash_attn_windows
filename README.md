# flash_attn_windows

**opt4** 是面向 Windows x64 和 NVIDIA `sm_120` 的原生 FlashAttention 2.7.3 构建。在 RTX 5070 Ti 上，预留 65,536 个 token、头维度为 60 的两种单 token 追加解码相对 opt2 达到 322.10× 和 242.47×。同一 CUDA 上下文中的 YOLOv13n 整模型配对加速为 1.11×。[opt4 发布页](https://github.com/quzhichen479-gif/flash_attn_windows/releases/tag/v2.7.3-win-sm120-opt4) · [逐轮解码结果](./benchmarks/results/rtx5070ti-opt4-decode.json)

## 安装 opt4

| wheel | 注意力头维度 | 下载 | SHA-256 |
| --- | --- | --- | --- |
| 完整版，112.7 MiB | `1–256` | [sm120.opt4](https://github.com/quzhichen479-gif/flash_attn_windows/releases/download/v2.7.3-win-sm120-opt4/flash_attn-2.7.3%2Bcu130.torch2.11.sm120.opt4-cp311-cp311-win_amd64.whl) | `4a1c3ebb1fadf04bf7d44d6fdb2d8de36f1c2ceeaba927b935dd6817d44b70fd` |
| YOLOv13 轻量版，13.4 MiB | `1–32` | [sm120.yolo32opt4](https://github.com/quzhichen479-gif/flash_attn_windows/releases/download/v2.7.3-win-sm120-opt4/flash_attn-2.7.3%2Bcu130.torch2.11.sm120.yolo32opt4-cp311-cp311-win_amd64.whl) | `4c7438816a4ba13e1b3f3a00ea18830f25767c5b10c068c19a66b44d2ddca6ba` |

两种 wheel 均用于 CPython 3.11 和 PyTorch `2.11.0+cu130`，包含 `sm_120` 原生设备代码和 `compute_120` PTX，支持 FP16 和 BF16。RTX 5070 Ti 上，头维度大于 192 的反向计算要求 `dropout_p=0`。在已经安装匹配 PyTorch 的环境中，从下载目录运行以下命令。选择轻量版时换成对应文件名。[校验和清单](https://github.com/quzhichen479-gif/flash_attn_windows/releases/download/v2.7.3-win-sm120-opt4/SHA256SUMS.txt)

```powershell
python -m pip install --no-deps ".\flash_attn-2.7.3+cu130.torch2.11.sm120.opt4-cp311-cp311-win_amd64.whl"
python -c "import torch, flash_attn_2_cuda as ext; print(torch.__version__, torch.cuda.get_device_name(), ext.__file__)"
```

## opt2 的修复与优化

- 修正单 token 批量 GQA 推理的批次步长。变长 GQA 允许同一批次中出现零长度查询。
- 修正 `torch.compile` 下 Q、K、V 复用同一张量时遗漏梯度，以及无 dropout 时 RNG 元数据与实际输出形状不一致的问题。Dropout 反向使用前向保存的 RNG 状态。
- 修复去填充时重复索引的梯度累加、空序列以及重叠掩码的计数。反向工作区偏移使用 64 位运算，KV-cache 在分配和启动内核前检查参数。
- QKV/KV 打包推理直接在 C++ 中取得张量视图。变长推理在只请求输出时省去辅助张量。FP16、`head_dim=32` 的部分自注意力形状使用实测选定的 32 行分块。

完整版通过 26 项回归检查，轻量版通过 20 项。测试覆盖各发布维度的反向计算、FP32 参考对照、混有空行的 GQA、掩码与 ALiBi、共享输入的编译态梯度等。宽偏移修复通过源码核对与常规尺寸回归验证，大显存极限尺寸尚未实测。[回归用例](./tests/test_opt2.py)

## opt1 与 opt2 的实测对照

对照双方为**已发布的优化版 opt1**和 opt2 完整版。下表来自同一块 RTX 5070 Ti 上的 15 轮交替配对测量。每次切换进程后先预热，计时使用相同的块长度。倍数是每一对的 `opt1 耗时 / opt2 耗时` 的中位数，大于 1 表示 opt2 更快。四分位区间反映轮间波动。GPU 在测量时也有其他负载。

| FP16 场景 | 配对中位加速 | 四分位区间 | opt2 较快轮次 |
| --- | ---: | ---: | ---: |
| P4 稠密 `(4,400,2,32)` | 1.00× | 0.76–1.15 | 7/15 |
| P5 稠密 `(1,400,4,32)` | 0.94× | 0.67–1.01 | 6/15 |
| P5 稠密 `(8,400,4,32)` | 0.84× | 0.70–1.07 | 6/15 |
| 稠密 `(1,256,4,32)` | 1.01× | 0.92–1.18 | 8/15 |
| QKV 打包 `(1,128,3,2,32)` | 1.27× | 0.96–1.49 | 11/15 |
| 变长，4 段共 322 个 token | 2.04× | 1.17–3.59 | 12/15 |
| 稠密 `(4,1024,8,32)` | 1.00× | 1.00–1.03 | 10/15 |
| P4 前向与反向 | 0.95× | 0.70–0.98 | 2/15 |
| CUDA Graph `(1,256,4,32)` | 1.27× | 1.20–2.53 | 15/15 |
| CUDA Graph `(8,400,4,32)` | 1.21× | 1.13–1.21 | 15/15 |
| YOLOv13n 原生 `predict`，单图 | 0.98× | 0.90–1.09 | 7/15 |

CUDA Graph 两行用 CUDA Event 计量捕获后的 GPU 运算。其余行计量同步墙钟时间。YOLOv13n 使用同一权重、同一张预先读入的 `bus.jpg`、方形 `640×640` 输入、FP16 和 batch 1，包含预处理、模型前向和后处理。两版的 6 个检测框、类别及置信度完全一致。整模型配对结果为 **0.98×**，本次数据未显示稳定的整模型加速，也未达到相对 opt1 的 100× 目标。[正式逐轮样本](./benchmarks/results/rtx5070ti-opt2.json) · [短计时块试测](./benchmarks/results/rtx5070ti-opt2-short.json)

## opt4 相对 opt2 的解码性能

在 RTX 5070 Ti 上，每行预留 65,536 个 token 的稠密 KV-cache 使用 FP16、batch 8、16 个查询头和 4 个 KV 头。每次调用为每行追加一个 token。滑窗用例的各行起始长度在 63,480 至 65,279 之间。两个完整版 wheel 交替测量 15 轮，每个计时块连续调用 32 次后同步 GPU。耗时列为单次摊销墙钟时间的中位数，加速列为逐轮耗时比的中位数。[逐轮样本、环境与 wheel 校验值](./benchmarks/results/rtx5070ti-opt4-decode.json)

| 追加解码场景 | opt2 | opt4 | 配对加速 | 四分位区间 |
| --- | ---: | ---: | ---: | ---: |
| 头维度 60，起始有效长度 128，完整注意力 | 4,883.42 µs | 16.80 µs | 322.10× | 275.02–339.28× |
| 头维度 60，GPU 逐行长度，128-token 滑窗 | 4,876.04 µs | 19.22 µs | 242.47× | 186.61–362.56× |
| 头维度 64，同一滑窗和逐行长度 | 24.48 µs | 24.79 µs | 0.97× | 0.87–1.12× |

opt2 为未按 8 对齐的头维度补齐数据，再把追加结果从临时张量复制回整块缓存。opt4 对单查询、只取输出、头维度不超过 128 的短解码使用一个 CUDA 内核计算 FP32 点积和 softmax，并直接写入新 token。该路径要求能从统一长度、物理容量或显式窗口确定至多 256 个可见键。请求 LSE、旋转位置编码、ALiBi 或显式多路 split 时使用通用注意力路径。其他未对齐的稠密解码也可按有效行与滑窗范围搬运缓存。基准轮换四组 Q/K/V 和追加位置，核对每次写入及 FP32 参考输出。两个头维度 60 用例的最大绝对误差为 0.000302，新写入的 K/V 逐元素一致。[源码改动](./flash-attn-sm120-opt3-to-opt4.patch) · [数值回归](./tests/test_opt3.py)

YOLOv13n 使用稠密注意力。P5 的 batch 1、400 token、4 头输入采用 32 行 × 256 列分块。同一 CUDA 上下文的 30 轮配对中，P5 的 GPU 时间由 5.77 µs 变为 5.64 µs，配对加速 1.02×。同一权重、同一张 `bus.jpg` 的完整 `predict` 由 25.58 ms 变为 23.64 ms，配对加速 1.11×，四分位区间 0.88–1.41×。原有双进程基准的 15 轮整模型配对为 1.47×。两轮对照中，6 个检测框的位置、类别与置信度均逐元素一致。[同一上下文的原始结果](./benchmarks/results/rtx5070ti-opt4-shared-yolo.json) · [原有基准的完整结果](./benchmarks/results/rtx5070ti-opt4-standard.json)

完整版通过 61 项 GPU 回归，轻量版通过 55 项，离线构建测试通过 28 项。轻量版支持头维度 1–32。完整版本地构建重新编译了主机绑定、P5 内核与缓存内核，复用经 SHA-256 核对且编译参数一致的 84 个 CUDA 对象文件。轻量版通过下方标准入口全量编译。

## 从源码构建 opt4

opt4 包含 opt3 的 KV-cache 解码修复。整数缓存长度按查询批次解释，支持缓存行重排和分页。单 token GQA 追加按新 KV 的长度校验容量。只取输出时省去最终的 FP32 LSE 张量，减少 `4 × batch × 查询头数 × 查询长度` 字节的输出空间。多个 split 仍保留归并所需的中间结果。只读稠密缓存使用统一整数长度时可直接读取有效前缀，省去一次设备长度向量分配和填充。[opt3 增量补丁](./flash-attn-sm120-opt2-to-opt3.patch) · [数值回归](./tests/test_opt3.py)

构建环境为 Windows x64、CPython 3.11、PyTorch `2.11.0+cu130`、VS 2022 x64 C++ Build Tools（MSVC 19.44+）、匹配的 CUDA 13.x Toolkit、Ninja、setuptools、wheel 和 packaging。默认目标是 `sm_120`，参考工具链为 CUDA 13.3。工具链预检会编译一个小内核，无需 GPU。

脚本固定 FlashAttention 提交 `89c5a7dd4e6a8644575bd0c04a286f48c42763ec` 和 CUTLASS 提交 `c506e16788cb08416a4a57e11a9067beeee29420`，依次校验并应用六份补丁，包含右侧滑窗边界修正、P5 小分块和 opt4 解码优化。默认目录缺失时会克隆源码。显式传入的目录须已初始化 CUTLASS，处于固定提交的原始状态或某个完整补丁阶段。已暂存的修改、部分补丁和额外的非忽略文件会触发报错。构建脚本在新的临时检出中编译。[构建入口](./build_win_sm120.ps1) · [补丁校验值](./build_win_sm120.py) · [滑窗与缓存形状修复](./flash-attn-sm120-opt3-window-fix.patch)

```powershell
# 仅验证源码与补丁，也可传入 -SourceDir 指向已有检出
.\build_win_sm120.ps1 -VerifyOnly
.\build_win_sm120.ps1 -SourceDir 'D:\src\flash-attention' -PreflightOnly

# 完整版或仅 head_dim <= 32 的轻量版
.\build_win_sm120.ps1 -PythonExe python -MaxJobs 3
.\build_win_sm120.ps1 -PythonExe python -HeadDims 32 -OutputDir 'D:\wheels' -MaxJobs 3

# 离线构建测试。安装候选 wheel 后，在目标 GPU 上运行数值回归
python -m unittest discover -s tests -p test_build_win_sm120.py -v
python -m pytest -q tests/test_opt2.py tests/test_opt3.py

# 同卡、相同环境下比较已发布的 opt2 与本次构建
python benchmarks/compare_wheels.py --baseline $opt2Wheel --candidate $candidateWheel --rounds 15 --output results.json

# 另测 64K 缓存的单 token 追加，包括头维度 64 的对照
python benchmarks/compare_wheels.py --baseline $opt2Wheel --candidate $candidateWheel --cases append_uniform_d60_64k append_window_d60_64k append_window_d64_64k --rounds 15 --output decode.json
```

默认输出位于本仓库的 `dist/sm120-*/`。每次构建写入独立目录，包含经校验的 wheel 和记录工具链、补丁及 wheel SHA-256 的 `build-manifest.json`。完整版和轻量版默认标识分别为 `sm120.opt4`、`sm120.yolo32opt4`，`-NoPtx` 时追加 `.noptx`。配对基准包含统一有效长度解码和强制四路 split 解码，可加 `--yolov13` 指向含权重及测试图像的本地 YOLOv13 检出。[测量脚本](./benchmarks/compare_wheels.py)

<details>
<summary>历史版本 opt1 的构建、下载与性能记录</summary>


面向 **Windows x64** 与 **NVIDIA Blackwell 消费级架构（`sm_120`，如 RTX 5070 Ti / RTX 5080 / RTX 5090）** 的 **FlashAttention 2.7.3** 原生优化构建。

本项目在原生 Windows CUDA 扩展 `flash_attn_2_cuda.cp311-win_amd64.pyd` 的基础上，系统修复了上游 v2.7.3 及早期移植版中存在的 **11 项功能与崩溃缺陷**，并针对 `sm_120` 架构（99 KB opt-in 共享内存）重构了前/反向 CUDA 内核配置与 C++ 零开销推理快路径，原生兼容 **YOLOv13**、**ViT**、**RT-DETR**、**Diffusion** 与主流 **LLM**（支持全部 `head_dim <= 256`）。

---

## 核心特性与优化亮点

- **全维度原生支持（`head_dim <= 256`）**：完整版覆盖 `head_dim = 32 / 64 / 96 / 128 / 160 / 192 / 256` 及任意非 32 倍数维度（如 `12 / 16 / 24 / 28 / 48 / 80 / 224`），同时提供 13.2 MB 轻量版专为 YOLOv13（`head_dim <= 32`）打造。
- **零开销 C++ 推理快路径（`fwd_inference`）**：无梯度推理自动跳过 `torch.autograd.Function` 与 `torch.ops` Python↔C++ 双重调度开销，免除 `softmax_lse` / `p` / `rng_state` 三项冗余 CUDA 分配及 `gLSE` 全局写回（完整保留 `torch.compile` 与训练反向兼容性），小 batch 推理较初版提速最高 **5.99x**。
- **`sm_120` 零溢出高占用率内核**：
  - `head_dim=32` 前向改用 `64×64, 4 warps, Is_Q_in_regs + Share_Q_K_smem`：寄存器从 `232–255`（最高 1360 B 栈溢出）降至 **`92–128`（0 溢出）**，SMEM 从 24 KB 降至 **8 KB**（4–5 CTAs/SM），且完美整除 YOLOv13 P3 `N=1600`。
  - `head_dim=32` 反向改用 `64×64, 8 warps, V_in_smem`：寄存器从 `255 + 40..288 B` 栈溢出降至 **`125–128`（0 溢出）**，SMEM 从 96 KB 降至 **36 KB**（2 CTAs/SM），训练前+反向提速 **1.39x–1.93x**。
  - `head_dim=64 / 96 / 128 / 160` 修正 `sm_120` 共享内存识别逻辑，`head_dim=128` 采用 `64×64`（2 CTAs/SM）较上游误选配置提速 **1.56x–1.59x**。
- **11 项关键 Bug 修复**：修复 `bwd`/`varlen_bwd` 传 `rng_state=None` 的 `0xC0000005` 段错误与设备端非法访存、`mha_fwd_kvcache` GQA+`out_` 形状错误、`seqlen_q=0` / `seqlen_k=0` 启动崩溃与空张量步长错误、`hardware_info.h` 遇错 `exit(1)` 强杀进程、Split-KV 合并越界写与误触发、`hdim=256` dropout 反向静默垃圾梯度、中文 Windows MSVC `UnicodeDecodeError` 以及无 `einops` 时的 `bert_padding` 导入失败。
- **体积压缩与前向兼容**：启用 CUDA 13.3 `--compress-mode=size` 压缩 fatbin（YOLOv13 轻量版 `.pyd` 从 49.9 MB 缩减至 **14.2 MB**），并内嵌 `compute_120` PTX 提供 `sm_12x` 前向兼容。

完整技术审计与调优细节见 [OPTIMIZATION_REPORT.md](./OPTIMIZATION_REPORT.md)。

---

## 下载与版本选择

推荐优先从 [Releases (`v2.7.3-win-sm120-opt`)](https://github.com/quzhichen479-gif/flash_attn_windows/releases/tag/v2.7.3-win-sm120-opt) 下载预编译 wheel：

| 版本 | 适用场景 | 体积 | 下载链接 | SHA-256 |
| --- | --- | ---: | --- | --- |
| **完整通用版 (`sm120.opt`)** | **推荐**：YOLOv13、ViT、RT-DETR、Diffusion、LLM（全部 `head_dim <= 256`） | 202.8 MB | [GitHub Release 下载](https://github.com/quzhichen479-gif/flash_attn_windows/releases/download/v2.7.3-win-sm120-opt/flash_attn-2.7.3+cu130.torch2.11.sm120.opt-cp311-cp311-win_amd64.whl) | `14149619A28589A39C1DEBAACC262A8CFDDC63C6C28DD8CC15D82C0BCEEBBB27` |
| **YOLOv13 轻量优化版 (`sm120.yolo32opt`)** | YOLOv13 专用（`head_dim <= 32`，含 `12/16/24/28/32`，极小体积） | 13.2 MB | [仓库直链](./flash_attn-2.7.3+cu130.torch2.11.sm120.yolo32opt-cp311-cp311-win_amd64.whl) · [Release](https://github.com/quzhichen479-gif/flash_attn_windows/releases/download/v2.7.3-win-sm120-opt/flash_attn-2.7.3+cu130.torch2.11.sm120.yolo32opt-cp311-cp311-win_amd64.whl) | `3C5BE4193D1387C26CFDC0632279010FEC262DE81F98144DA237A9D56C341154` |
| 统一源码补丁 & 一键脚本 | 从源码自定义构建 | 92 KB | [优化补丁](./flash-attn-v2.7.3-win-sm120-opt.patch) · [构建脚本](./build_win_sm120.ps1) | `4D088DFB7F720315230A0CFD5356C7ABBE7654653AC3CF964D379354A837AAC5` |
| 初版归档 (`sm120.yolo32`, Legacy) | 仅作历史对照（仅 `head_dim == 32`） | 13.4 MB | [旧版 wheel](./flash_attn-2.7.3+cu130.torch2.11.sm120.yolo32-cp311-cp311-win_amd64.whl) · [旧补丁](./flash-attn-v2.7.3-win-yolo32.patch) | `30002068D37C65622F11FB177A67680C9AF48DC209D4E60F7A49250BDA04FF48` |

### 环境兼容性

| 项目 | 要求 |
| --- | --- |
| 操作系统与 Python | Windows x64，CPython 3.11 |
| PyTorch | `2.11.0+cu130` |
| GPU 架构 | NVIDIA Blackwell 消费级 `sm_120`（含 `compute_120` PTX），已在 **RTX 5070 Ti** 上完成全量验证 |
| 精度与算子 | FP16 / BF16 前向、推理快路径、反向、Varlen、KV-Cache、GQA/MQA、Causal、Local Window、Softcap、ALiBi、Deterministic Bwd、`torch.compile` |

---

## 性能实测（RTX 5070 Ti `sm_120`，FP16）

以下为多轮交替 A/B 实测最小值（40/40 项全维度数值精度与边界回归测试 0 失败，FP16 前向最大误差 `<= 0.00049`，反向梯度误差 `<= 0.00083`）：

| 测试场景 | 初版 `yolo32` | 优化版 `sm120.opt` | 相对初版 | 相对 PyTorch SDPA | 相对 YOLOv13 手写 $O(N^2)$ |
| --- | ---: | ---: | ---: | ---: | ---: |
| 推理 Small B1 `(1, 128, 2, 32)` (Event) | 49.2 μs | **8.2 μs** | **5.99x** | 1.00x（CUPTI 核 **2.46x**） | **23.3x** |
| 推理 YOLOv13 P4 B1 `(1, 400, 8, 32)` (Event / CUPTI) | 56.1 / 7.6 μs | **22.1 / 5.3 μs** | **2.53x / 1.43x** | **3.31x** (CUPTI) | **40.1x**（核级 **~187x**） |
| 推理 YOLOv13 P4 B32 `(32, 400, 8, 32)` (CUPTI) | 96.0 μs | **74.7 μs** | **1.29x** | **2.87x** | **18.0x** |
| 推理 YOLOv13 P3 B16 `(64, 1600, 4, 32)` (Event) | 987.5 μs | **905.2 μs** | **1.09x** | **3.05x** | **~99.3x**（手写 89.9 ms） |
| 推理 ViT `(8, 1024, 8, 64)` (Event) | 崩溃不支持 | **189.8 μs** | 不可用→可用 | **2.05x** | **11.7x** |
| 推理 LLM `(4, 2048, 8, 128)` (Event) | 崩溃不支持 | **746.4 μs** | 不可用→可用 | **2.51x** | **6.4x** |
| 推理 LLM `(2, 4096, 8, 128)` (Event) | 崩溃不支持 | **1486.6 μs** | 不可用→可用 | **2.48x** | **8.7x** |
| 训练前+反向 P4 B32 `(32, 400, 8, 32)` (Event) | 511.0 μs | **309.6 μs** | **1.65x** | — | — |
| 训练前+反向 P3 B16 `(64, 1600, 4, 32)` (Event) | 6517.7 μs | **3378.3 μs** | **1.93x** | — | — |
| 训练前+反向 Long `(4, 4096, 8, 32)` (Event) | 4147.6 μs | **2987.1 μs** | **1.39x** | — | — |

---

## 安装与验证

### 1. 安装 wheel

在已安装匹配 PyTorch（`2.11.0+cu130`）的 Python 3.11 环境中执行：

```powershell
# 完整通用版（支持 head_dim <= 256）
python -m pip install --no-deps --force-reinstall ".\flash_attn-2.7.3+cu130.torch2.11.sm120.opt-cp311-cp311-win_amd64.whl"

# 或 YOLOv13 轻量版（支持 head_dim <= 32）
python -m pip install --no-deps --force-reinstall ".\flash_attn-2.7.3+cu130.torch2.11.sm120.yolo32opt-cp311-cp311-win_amd64.whl"
```

### 2. 基础前向与反向验证

```python
import torch
from flash_attn.flash_attn_interface import flash_attn_func

print("GPU:", torch.cuda.get_device_name(), "CC:", torch.cuda.get_device_capability())

# 完整版可测试 head_dim=32/64/128/256；轻量版请使用 head_dim <= 32
for d in (32, 64, 128):
    q = torch.randn(2, 256, 4, d, device="cuda", dtype=torch.float16, requires_grad=True)
    with torch.no_grad():
        out_inf = flash_attn_func(q, q, q)  # 自动走零开销 C++ fwd_inference 快路径
    out_tr = flash_attn_func(q, q, q)
    out_tr.sum().backward()
    torch.cuda.synchronize()
    assert torch.isfinite(out_inf).all() and torch.isfinite(q.grad).all()
    print(f"head_dim={d} OK:", out_inf.shape, out_inf.dtype)
```

### 3. YOLOv13 集成验证

在原版 YOLOv13 仓库根目录执行：

```python
from ultralytics import YOLO
from ultralytics.nn.modules.block import USE_FLASH_ATTN

assert USE_FLASH_ATTN, "YOLOv13 未加载 FlashAttention"
model = YOLO("yolov13n.pt")
model.predict("ultralytics/assets/bus.jpg", device=0, imgsz=640, save=False)
```

---

## 从源码一键重建

构建依赖：Visual Studio 2022 Build Tools（MSVC 19.44+）、CUDA Toolkit 13.3（或 >=12.8）、Python 3.11、PyTorch `2.11.0+cu130`、`ninja`、`setuptools`、`wheel`、`packaging`。

上游版本固定为 [FlashAttention v2.7.3](https://github.com/Dao-AILab/flash-attention/tree/v2.7.3) (`89c5a7dd4e6a8644575bd0c04a286f48c42763ec`) 及 CUTLASS 子模块 (`c506e16788cb08416a4a57e11a9067beeee29420`)。

使用仓库内置脚本 [build_win_sm120.ps1](./build_win_sm120.ps1)（自动探测 VS 2022 `vcvars64.bat`，无需手动打中文编码补丁）：

```powershell
# 构建完整版（head_dim = 32..256）
.\build_win_sm120.ps1 -PythonExe "python" -MaxJobs 4

# 构建 YOLOv13 轻量版（head_dim <= 32，约 2–4 分钟）
.\build_win_sm120.ps1 -PythonExe "python" -HeadDims "32" -LocalVersion "cu130.torch2.11.sm120.yolo32opt" -MaxJobs 4
```

可选环境变量（直接运行 `python setup.py bdist_wheel` 时生效）：
- `FLASH_ATTN_HEAD_DIMS`：按分号指定编译维度，如 `"32"` 或 `"32;64;128"`（默认全部 7 档 `32..256`）
- `FLASH_ATTN_CUDA_ARCHS`：目标算力，如 `"120"`
- `FLASH_ATTN_INCLUDE_PTX`：设为 `"1"`（默认）嵌入 `compute_120` PTX；设为 `"0"` 仅编译 `sm_120` cubin
- `MAX_JOBS` / `NVCC_THREADS`：控制并行编译任务数（建议 32 GB 内存机器设 `MAX_JOBS=4..5, NVCC_THREADS=1`）

---

</details>

## 许可证

本仓库的补丁、脚本与文档采用 [MIT 许可证](./LICENSE)。预编译 wheel 中的 FlashAttention 及相关上游源码遵循 FlashAttention 的 [BSD 3-Clause 许可证](./licenses/flash-attention/LICENSE)，上游贡献者名单见 [AUTHORS](./licenses/flash-attention/AUTHORS)。
