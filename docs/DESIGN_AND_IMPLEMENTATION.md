# 设计与实现文档：面向国产操作系统 StarryOS 的 ACT 模型适配与实时推理优化

> **赛题**：2026 全国大学生计算机系统能力大赛操作系统设计赛（中西部与华南区域赛 · OS 功能挑战）——面向具身智能的国产操作系统 ACT 模型适配与实时推理优化（任务一 · 优秀难度）  
> **目标平台**：Sipeed LicheeRV Nano（Sophgo SG2002 / CV181x，RISC-V C906 @ 1 GHz，1 TOPS INT8/BF16 TPU，256 MiB DDR）  
> **目标操作系统**：StarryOS 10.0.0（国产 Rust 宏内核操作系统）及 Buildroot Linux 5.10.4（对照与开发基线）

---

## 1. 任务背景与工程目标

具身智能策略模型 **ACT (Action Chunking with Transformers)** 以单目 RGB 图像（3×224×224）、机器人本体状态（2 维左右轮速度）及 CVAE 隐变量（32 维）为输入，经 ResNet-18 视觉主干与 4 层 Encoder / 7 层 Decoder Transformer 一次性预测未来 8 步 3 维动作块（`[8, 3]`，含左轮速度、右轮速度、夹爪目标）。

在资源受限的边缘 RISC-V 开发板 SG2002（256 MiB 总内存，单核 C906 应用核）及国产操作系统 StarryOS 上部署 ACT 面临四重核心挑战：
1. **零 Python 端到端闭环**：边缘控制节点需在无 Python/PyTorch/OpenCV 重型依赖条件下，直接从原始图像与机器人状态完成预处理、TPU 推理、动作反归一化与转向控制决策。
2. **控制精度与量化敏感性矛盾**：ACT 的左右轮差速转向信号幅值极小（典型值 `0.005–0.02`），粗暴 INT8 量化极易引发灾难性的转向反转。
3. **计算延迟与内存墙双重约束**：全 BF16 模型体积达 95.3 MiB、ION 占用 96.88 MiB、TPU 前向 86.47 ms；而在 StarryOS 上整板仅 254 MiB 可用物理内存，且 `/dev/ion` 与 VFS `PageCache` 共享全局连续页分配器，内存余量极为敏感。
4. **跨操作系统一致性与可观测性**：需在 StarryOS 实板稳定调用 `/dev/cvi-tpu0` 与 `/dev/ion`，证明与 Buildroot / PyTorch FP32 数值一致，并在缺乏 Linux ION debugfs 时给出可靠的内存与零泄漏观测。

---

## 2. 系统总体架构

本项目构建了从模型离线分析编译到 StarryOS 实板纯 C 端到端推理的完整工具链与运行时架构：

```mermaid
flowchart LR
    subgraph Offline["离线构建与量化消融 (x86_64 / TPU-MLIR)"]
        A["Proj57 PyTorch FP32<br/>(666 帧黄金参考)"] --> B["PMU 逐层/引擎剖析<br/>(summarize_pmu.py)"]
        A --> C["7 区间有符号转向<br/>分层校准集 (64 帧)"]
        B --> D["靶向混合精度编译<br/>(compile_targeted_models.py)"]
        C --> D
        D --> E["act_backbone_stage7.cvimodel (91.4 MB)<br/>late34_encoder_ffn.cvimodel (76.1 MB)"]
    end

    subgraph Board["LicheeRV Nano SG2002 实板 (StarryOS 10.0.0 / Buildroot)"]
        F["原始 320x240 JPEG<br/>+ 原始状态 [0.0, 0.0]"] --> G["act_e2e_infer (54.2 KiB 纯 C)<br/>stb_image 解码 + Q15 双线性缩放 + LUT 归一化"]
        G --> H["CVIRuntime 1.4.0<br/>/dev/ion + /dev/cvi-tpu0"]
        E --> H
        H --> I["动作分位数反归一化<br/>turn_delta = right_vel - left_vel"]
        I --> J["转向决策 (LEFT / RIGHT / STRAIGHT)<br/>+ /proc/meminfo 实时内存观测"]
    end
```

### 核心模块划分
- **端到端纯 C 推理引擎 (`src/act_e2e_infer.c`)**：编译并 strip 后仅 **55,520 B（54.2 KiB）**，动态链接 `libcviruntime.so` 与 musl libc，单次模型加载支持连续多帧推理，零 Python 依赖。
- **高吞吐批量回归基准 (`src/act_packed_bench.c`)**：面向 666 帧全语料回归验证，采用顺序打包二进制语料与双缓冲多线程预取，消除零碎小文件 I/O 瓶颈。
- **硬件零拷贝探针 (`src/vpss_probe.c`)**：在 Buildroot 上调用 CV181x 硬件 VPSS 完成缩放并通过 `CVI_NN_SetTensorPhysicalAddr` 将输出物理地址直接绑定给 TPU，验证零拷贝通路正确性。
- **离线量化与控制安全门禁 (`model-build/`)**：包含 PyTorch FP32 黄金参考生成、PMU 剖析、分层校准、混合精度编译与 602 帧 holdout 控制安全评估。

---

## 3. 性能剖析与靶向混合精度量化优化

### 3.1 基线 TPU PMU 逐层剖析

对全 BF16 基线模型（Buildroot 前向 **86.47 ms**、ION **96.88 MiB**）在 SG2002 上采集硬件 PMU（700 MHz 时钟，详见 [evidence/pmu-summary.json](../evidence/pmu-summary.json)）：

| 模块 | 活跃耗时 (ms) | 耗时占比参考 | 去重权重体积 (MiB) | 主要算子特征 |
|---|---:|---:|---:|---|
| **Backbone (ResNet-18)** | **46.97** | 54.6% | 21.32 | `TIU BF16 Convolution`（43.42 ms）为主，计算瓶颈 |
| **Transformer Encoder** | **25.67** | 29.8% | **33.11** | `TIU BF16 MatMul` + `TDMA Matrix Load` 带宽瓶颈 |
| **Transformer Decoder** | **12.71** | 14.8% | **38.65** | 权重最大（38.65 MiB），但直接驱动动作输出头，量化极敏感 |
| Vision Projection / State / Action Head / Glue | 0.64 | 0.7% | 1.14 | 占比极低，保持 BF16 |
| **引擎级总计** | TIU 71.99 / TDMA 43.18 | Trace Span 86.00 ms | 权重段 94.22 MiB | 100% 静态 TPU 子图（`TPU_STATIC`），无 CPU 回退算子 |

**关键洞察**：
1. **延迟主矛盾在 Backbone 与 Encoder**：二者合计贡献 **84.5%** 的计算耗时；
2. **显存主矛盾在 Transformer 权重**：Encoder + Decoder 权重合计达 **71.76 MiB**（占整网 76%）；
3. **CV181x W8BF16 探测结论**：实测 CV181x 后端对 Transformer `W8BF16` 编译生成的权重段与指令段与 BF16 完全一致，无法通过权重量化 W8BF16 获益，必须通过精准的激活+权重 **INT8 混合精度**实现加速与减容。

### 3.2 7 区间有符号转向分层校准与控制安全门禁

为避免校准集偏向直行或单一转向导致差速信号被截断，[prepare_calibration.py](../model-build/prepare_calibration.py) 根据 PyTorch FP32 首步转向差 `turn_delta = right_vel - left_vel` 将 666 帧语料划分为 7 个有符号强度区间：
`(-∞, -0.02], (-0.02, -0.01], (-0.01, -0.005], (-0.005, 0.005], (0.005, 0.01], (0.01, 0.02], (0.02, +∞)`，按 `[8, 8, 12, 8, 12, 8, 8]` 配额固定种子（seed=57）抽取 **64 帧**作为校准集，剩余 **602 帧**作为严格隔离的 Holdout 回归集（其中 **406 帧**处于 `|turn_delta| > τ` 非死区，暂定死区 $\tau = 0.005$）。

### 3.3 8 组靶向混合精度消融实验结果

基于 [compile_targeted_models.py](../model-build/compile_targeted_models.py) 在 Buildroot 实板回放全部 666 帧并在 602 帧 Holdout 上核对 PyTorch FP32（详见 [evidence/targeted-comparison.json](../evidence/targeted-comparison.json)）：

| 候选方案 | INT8 量化范围 | TPU 前向 (ms) | ION (MiB) | 非死区反转数 (406 帧) | 压入死区帧数 | 首步转向 P99 误差 | Chunk RMSE | 验收结论 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 全 BF16（基线） | 无 | 86.47 | 96.88 | 0 | — | 基线 | 基线 | 回归基线 |
| `stage7`（提交基线） | Backbone Stage 4 | 77.15 | 88.77 | **0** | 3 | **0.00149** | **0.000495** | 通过（已上 StarryOS） |
| `late34` | Backbone Stage 3+4 | 70.05 | 86.70 | **0** | 1 | 0.00166 | 0.000787 | 通过 |
| `late234` | Backbone Stage 2+3+4 | 62.98 | 86.16 | **0** | 0 | 0.00380 | 0.001438 | 通过（ION 降幅有限） |
| `decoder_ffn` | Decoder FFN MatMul | 84.40 | 84.34 | **59 (失败)** | 52 | 0.01836 | 0.004940 | 淘汰：Decoder 极敏感 |
| `ffn` | Encoder+Decoder FFN | 78.07 | 71.78 | **59 (失败)** | 52 | 0.02024 | 0.004929 | 淘汰：Decoder 引发反转 |
| `stage7_ffn` | Stage 4 + 全 FFN | 68.78 | 63.67 | **59 (失败)** | 49 | 0.01962 | 0.004954 | 淘汰：虽 <65 MiB 但 59 反转 |
| `late34_linear1` | Stage 3+4 + 全 FFN `linear1` | 65.79 | 74.14 | **59 (失败)** | 100 | 0.02014 | 0.005972 | 淘汰：Decoder `linear1` 仍致命 |
| **`late34_encoder_ffn`（最优）** | **Stage 3+4 + Encoder FFN** | **63.84** | **74.14** | **0** | **1** | **0.00188** | **0.000784** | **帕累托最优（已上 StarryOS）** |

**工程权衡结论**：
- 凡涉及 Decoder FFN INT8 的候选（`decoder_ffn` / `ffn` / `stage7_ffn` / `late34_linear1`）均导致 59 次灾难性转向反转；
- 将 INT8 精准收敛到 **ResNet Stage 3+4 + Transformer Encoder FFN** 并完整保护 Decoder 为 BF16 后，`late34_encoder_ffn` 在保证 **406/406 非死区帧零反转**、首步转向 P99 误差仅 **0.00188** 的前提下，将 Buildroot TPU 前向从 **86.47 ms 压至 63.84 ms（-26.2%，突破 65 ms 目标）**，ION 显存从 **96.88 MiB 压至 74.14 MiB（-23.5%）**。由于 `stage7_ffn` 证明进一步牺牲 Decoder 换取 <65 MiB ION 会破坏控制安全，本项目优先守住零反转底线并如实记录这一精度-显存权衡。

---

## 4. 端到端纯 C 流水线与系统级优化

### 4.1 零 Python 依赖端到端引擎与 Q15 定点视觉预处理 (`src/act_e2e_infer.c`)

1. **JPEG 解码**：嵌入单头文件 Public Domain/MIT 协议的 `stb_image.h`（开启 `STBI_ONLY_JPEG` / `STBI_NO_LINEAR` / `STBI_NO_HDR` 裁剪，strip 后整个可执行文件仅 **54.2 KiB**）。
2. **与 PIL 数值对齐的抗锯齿双线性缩放**：核对官方 `frame_000000.npz` / `frame_000227.npz` 发现官方预处理等价于 `PIL.Image.resize((224, 224), Image.BILINEAR)`（带 `filterscale = max(1, in/out)` 抗锯齿三角核）+ `/255.0` + ImageNet `(x - mean) / std`。我们在纯 C 中实现了完全等价的两遍可分离三角核重采样。
3. **C906 CPU 预处理定点与查表加速**：初版双精度浮点重采样在单核 1 GHz C906 上耗时 **60.6–61.9 ms**；将其重写为 **Q15 定点整数乘加权重（`int32_t`, `scale = 32768`）+ 3×256 项 ImageNet 归一化 `float` 查表（LUT）** 后，Buildroot 预处理耗时降至 **25.1–26.2 ms（加速 ~2.4×）**，且生成张量与官方 PIL 参考相比 `MAE = 0.00037`（仅 ±1 LSB JPEG IDCT 舍入差异），端到端转向输出误差小至 `0.000043–0.000329`。
4. **状态归一化与动作反归一化**：动态解析 `reference_params.json`，输入原始状态 `[left_vel, right_vel]` 按 $2 \cdot \frac{x - q_{01}}{q_{99} - q_{01}} - 1$ 归一化；推理输出 `[8, 3]` 按 $q_{01} + \frac{y + 1}{2}(q_{99} - q_{01})$ 反归一化，计算 `turn_delta = right_vel - left_vel` 并以 $\tau = 0.005$ 输出 `LEFT` / `RIGHT` / `STRAIGHT`。

### 4.2 离线回放双缓冲预取与硬件 VPSS 零拷贝探索

- **顺序打包 + 双缓冲预取 (`src/act_packed_bench.c`)**：原逐帧分散读取张量文件耗时高，全 BF16 离线流水线需 **148.05 ms/帧**；改用 `fixtures.f32pack` 顺序连续存储并引入 `POSIX_FADV_SEQUENTIAL` + 2-slot `pthread` 信号量双缓冲预取线程与 TPU 前向重叠后，BF16 吞吐降至 **87.15 ms/帧（-41.1%）**，666 帧输出逐字节一致。
- **硬件 VPSS → TPU 物理地址零拷贝探针 (`src/vpss_probe.c`)**：在 Buildroot 上实测利用 CV181x 硬件 VPSS 生成 224×224（stride 256 对齐）帧，通过 `CVI_NN_SetTensorPhysicalAddr` 将物理地址零拷贝绑定至独立对齐编译的 BF16 模型输入，两帧输出与拷贝路径逐字节一致（`VPSS_PHYSICAL_INPUT_MATCHES_COPY_FOR_TWO_FRAMES`，详见 [evidence/vpss-probe.log](../evidence/vpss-probe.log)），退出后 ION 占用归零。*注：实物摄像头 VI 采集与 StarryOS 上的 VPSS 零拷贝目前尚未验收，明确归为后续工作边界。*

---

## 5. StarryOS 10.0.0 实板适配、内核问题定位与对比分析

### 5.1 一次性安全引导与双模型实板端到端验证

由于 StarryOS 启动后未启用 USB RNDIS/NCM 网卡，本项目采用一次性 U-Boot FIT 引导方案（[scripts/uEnv-e2e.txt](../scripts/uEnv-e2e.txt)）：U-Boot 检测 `/boot/ACTONCE.TXT` 后加载 `starry-act.fit`，在跳转内核前通过 `fatrm` 销毁一次性标记，以 `init=/bin/sh -- .../run_starry_e2e.sh` 进入 StarryOS 自动完成双模型端到端验证、逐字节比对与日志落盘；复位后自动回退 Buildroot Linux，确保开发板零变砖风险。

### 5.2 StarryOS 内核级定位：`/dev/ion` 与 `PageCache` 连续页竞争导致 `ENOMEM`

首轮在 StarryOS 上运行 `run_starry_e2e.sh` 时，动态链接的 `act_e2e_infer` 成功启动但在加载 `act_backbone_stage7.cvimodel` 时触发：
```text
ion ioctl fail:: Out of memory
Assertion failed: 0 (../../src/soc/common/cvi_device_mem.cpp: mem_alloc_raw: 451)
```
通过排查 StarryOS 源码定位到明确内核根因：
1. 在 `drivers/tpu/sg2002-tpu/src/ion/heap.rs` 中，StarryOS 当前尚未实现独立的 Carveout 预留堆，`IonHeapType::Carveout` 回退调用 `axklib::dma::coherent_array_zero_with_align`，最终在 `os/arceos/modules/axruntime/src/klib.rs` 中调用全局页分配器 `ax_alloc::global_allocator().alloc_pages(..., UsageKind::Dma)`；
2. 这意味着 StarryOS 上 TPU 权重所需的 **86.2 MiB（`stage7`）或 72.6 MiB（`late34_encoder_ffn`）连续物理内存** 与 ext4 VFS `PageCache` 共享整板 254 MiB 全局物理内存；
3. 首轮脚本在加载模型**之前**执行了 `sha256sum act_backbone_stage7.cvimodel`，将 91.4 MB 模型数据提前读入 `PageCache` 并打散了连续空闲页块，导致随后的连续 DMA 申请失败。

**修复与验证**：
- 将 `sha256sum` 移至所有模型推理完成并释放内存**之后**执行，保证加载模型前全局物理页分配器无大块 `PageCache` 碎片；
- 同时通过阅读 `os/StarryOS/kernel/src/pseudofs/proc.rs` 发现，StarryOS 的 `/proc/meminfo` 将 `UsageKind::Dma` 计入总已用内存且定义 `MemAvailable = MemFree + PageCache`——因此在 `act_e2e_infer.c` 中加入模型加载前 / 加载后 / 清理后的 `/proc/meminfo` 采样，用 `MemAvailable` 差值准确剥离 `PageCache` 波动，首次在 StarryOS 上测得可靠的 DMA + 运行时内存占用及清理归还数据。

### 5.3 StarryOS 10.0.0 vs Buildroot 5.10.4 实板完整数据对照

完整原始日志见 [evidence/starry-e2e.log](../evidence/starry-e2e.log) 与 [evidence/buildroot-e2e-smoke.log](../evidence/buildroot-e2e-smoke.log)：

| 指标 | Buildroot · `stage7` | StarryOS · `stage7` | Buildroot · `late34_encoder_ffn` | **StarryOS · `late34_encoder_ffn`** |
|---|---:|---:|---:|---:|
| 操作系统 | Linux 5.10.4-tag- | **StarryOS 10.0.0** | Linux 5.10.4-tag- | **StarryOS 10.0.0** |
| 可执行文件大小 | 55,520 B | 55,520 B | 55,520 B | **55,520 B** |
| 模型文件大小 | 91,439,160 B | 91,439,160 B | 76,090,128 B | **76,090,128 B** |
| 模型冷加载耗时 | 8,174.3 ms | 26,190.6 ms | 6,789.4 ms | **21,296.6 ms**（-4.9 s） |
| 预处理耗时 (320×240 JPEG→NCHW) | 25.2–42.6 ms | 78.9–119.9 ms | 25.1–26.2 ms | **61.2–79.2 ms** |
| **TPU 前向均值 / P95** | 76.90 / 76.94 ms | 80.06 / 80.21 ms | **63.55 / 63.57 ms** | **66.84 / 67.03 ms** |
| 后处理耗时 | 0.004 ms | 0.018 ms | 0.004 ms | **0.018 ms** |
| **端到端耗时 (前向+前后处理)** | 102.1–119.5 ms | 159.0–200.0 ms | **88.7–89.8 ms** | **128.1–146.1 ms** |
| 进程峰值 RSS | 3,576 KiB | 2,788 KiB | 3,608 KiB | **3,092 KiB** |
| 运行时 ION / DMA 占用 | 88.77 MiB (ION) | 97.07 MiB (`MemAvail` Δ) | 74.14 MiB (ION) | **82.12 MiB** (`MemAvail` Δ) |
| 退出后内存释放核验 | ION = `0 B` | 残留 `123 KiB` (~99.9% 释放) | ION = `0 B` | **残留 `90 KiB` (~99.9% 释放)** |
| `frame_000000` (FP32 `+0.009020 LEFT`) | `+0.008691` **LEFT** | `+0.008691` **LEFT** | `+0.008691` **LEFT** | `+0.008691` **LEFT** |
| `frame_000227` (FP32 `-0.005805 RIGHT`) | `-0.005762` **RIGHT** | `-0.005762` **RIGHT** | `-0.005762` **RIGHT** | `-0.005762` **RIGHT** |
| 跨 OS 输出二进制一致性 | — | **逐字节一致 (`cmp` 0)** | — | **逐字节一致 (`cmp` 0)** |

### 5.4 StarryOS 系统级开销深度分析

通过对比同一二进制、同一模型在 StarryOS 与 Buildroot 上的实测数据，可以清晰识别 StarryOS 当前在 SG2002 上的三处系统级差异：
1. **TPU 纯前向高度接近 Linux**：`stage7`（80.06 vs 76.90 ms，+3.16 ms）与 `late34_encoder_ffn`（66.84 vs 63.55 ms，+3.29 ms）的差异高度稳定在 ~3.2 ms，说明 StarryOS `/dev/cvi-tpu0` 的提交/中断等待路径与 Buildroot 差距很小，主要来自少量 ioctl 与缓存维护开销；
2. **冷加载差距（21.3 s vs 6.8 s）**：StarryOS 下 SD 卡 ext4 大文件读取吞吐低于 Linux 5.10（约 3.5 MB/s vs 11.2 MB/s），叠加 `late34_encoder_ffn` 模型体积缩减 15.3 MB 后冷加载直接缩短了 **4.9 秒**；
3. **CPU 预处理差距（61–79 ms vs 25–26 ms）**：同一 Q15 定点代码在 StarryOS 下慢约 2.4–3×，推测与 StarryOS 当前未动态拉升 C906 CPU 频率或未启用部分缓存/页属性优化有关；同时 `late34_encoder_ffn` 在 StarryOS 上仍实现了 **128.1 ms（~7.8 FPS）** 的完整原始图像端到端推理。

---

## 6. 结论与后续演进方向

本项目在国产操作系统 StarryOS 10.0.0 与 SG2002 硬件平台上完成了 ACT 模型的纯 C 端到端 TPU 适配与系统级优化：
- **功能完整**：同一 54.2 KiB 纯 C 程序在 StarryOS 与 Buildroot 上均跑通从原始 JPEG + 原始机器人状态到左右轮速度与转向判断的完整链路，双模型均与 Buildroot 逐字节一致、与 PyTorch FP32 方向完全一致；
- **优化显著**：基于 PMU 剖析与控制安全门禁提出的 `late34_encoder_ffn` 将 Buildroot TPU 前向压至 **63.55–63.84 ms**、StarryOS TPU 前向压至 **66.84 ms**，ION/DMA 显存下降 **14.6–15.0 MiB**，602 帧 Holdout 回归 **0 转向反转**；
- **系统深度**：定位并规避了 StarryOS 全局页分配器与 `PageCache` 争夺连续 DMA 页导致的 `ENOMEM`，并基于 StarryOS `/proc/meminfo` 实现了无 debugfs 条件下的运行时 DMA 占用与零泄漏验收。

**后续工作**：
1. 在 StarryOS 内核为 `/dev/ion` 实现独立 Carveout 预留堆（对齐 DTB `ion-region`），彻底隔离 VFS `PageCache` 与大块 DMA 分配；
2. 将已在 Buildroot 跑通的硬件 VPSS 零拷贝链路移植至 StarryOS，进一步消除 61–79 ms CPU 缩放与拷贝开销，冲击 StarryOS 端到端 **>14 FPS**；
3. 接入真实 MIPI/UVC 摄像头 VI 采集与实车底盘串口控制闭环。

---

*外部代码来源、开源协议、自研增量及 AI 辅助使用声明详见 [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)；全部模型与二进制 SHA-256 摘要见 [evidence/SHA256SUMS.txt](../evidence/SHA256SUMS.txt)。*
