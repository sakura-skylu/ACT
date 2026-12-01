# 设计与实现文档：面向国产操作系统 StarryOS 的 ACT 模型适配与实时推理优化

> **赛题**：2026 全国大学生计算机系统能力大赛操作系统设计赛（中西部与华南区域赛 · OS 功能挑战）——面向具身智能的国产操作系统 ACT 模型适配与实时推理优化（任务一 · 优秀难度）  
> **目标平台**：Sipeed LicheeRV Nano（Sophgo SG2002 / CV181x，RISC-V C906 @ 1 GHz，1 TOPS INT8/BF16 TPU，256 MiB DDR）  
> **目标操作系统**：StarryOS 10.0.0（国产 Rust 宏内核操作系统）及 Buildroot Linux 5.10.4（对照与开发基线）

---

## 1. 任务背景与工程目标

具身智能策略模型 **ACT (Action Chunking with Transformers)** 以单目 RGB 图像（3×224×224）、机器人本体状态（2 维左右轮速度）及 CVAE 隐变量（32 维）为输入，经 ResNet-18 视觉主干与 **4 层 Encoder / 4 层 Decoder** Transformer 一次性预测未来 8 步 3 维动作块（`[8, 3]`，含左轮速度、右轮速度、夹爪目标）。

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

**Round 1 工程权衡结论**：
- 凡涉及 Decoder 全部 4 层 FFN INT8 的候选（`decoder_ffn` / `ffn` / `stage7_ffn` / `late34_linear1`）均导致 59 次灾难性转向反转；
- 将 INT8 收敛到 **ResNet Stage 3+4 + Transformer Encoder FFN** 后，`late34_encoder_ffn` 在保证 406/406 非死区帧零反转的前提下将前向压至 63.84 ms、ION 压至 74.14 MiB，但距 65 MiB 目标仍有 ~9 MiB 缺口。

### 3.4 Round 2 细粒度逐层消融：定位 Decoder 敏感层并同时突破 `<65 ms` 与 `<65 MiB`

为进一步定位 Decoder 59 次反转的精确根因并突破 `<65 MiB` 内存墙，本项目对 4 层 Decoder（`layers.0..3`）开展了逐层 FFN 单层消融、Encoder/Decoder Attention Q/K/V/Out 投影量化与 Backbone Stage 1–4 组合探索（共 13 组实板 666 帧回归，完整汇总见 [evidence/round2-comparison.json](../evidence/round2-comparison.json)）：

| 候选方案（Round 2） | INT8 量化范围（其余保持 BF16） | TPU 前向 (ms) | ION (MiB) | 非死区反转数 (406 帧) | 压入死区帧数 | 首步转向 P99 误差 | Chunk RMSE | 验收结论 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `late234_encoder_ffn` | Stage 2+3+4 + Enc FFN | 56.77 | 73.60 | **0** | 3 | 0.00552 | 0.001434 | 通过（较 R1 -7.07 ms） |
| `late234_encoder_all` | Stage 2+3+4 + Enc FFN & Attn 投影 | 55.02 | 69.58 | **0** | 7 | 0.00414 | 0.001429 | 通过（突破 70 MiB） |
| `late1234_encoder_ffn` | Stage 1+2+3+4 + Enc FFN | **48.89** | 73.05 | **0** | 56 | 0.01245 | 0.006628 | 仅作极速参考（Stage 1 压死区偏多） |
| `dec_l0_ffn` | `late234_enc_ffn` + 仅 Dec `L0` FFN | 56.22 | 70.46 | **0** | 6 | 0.00461 | 0.001482 | **关键发现：Dec L0 安全** |
| `dec_l1_ffn` | `late234_enc_ffn` + 仅 Dec `L1` FFN | 56.21 | 70.46 | **0** | 54 | 0.00575 | 0.001482 | Dec L1 零反转 |
| `dec_l2_ffn` | `late234_enc_ffn` + 仅 Dec `L2` FFN | 56.21 | 70.46 | **0** | 44 | 0.00706 | 0.001854 | Dec L2 零反转 |
| `dec_l3_ffn` | `late234_enc_ffn` + 仅 Dec `L3` FFN | 56.26 | 70.46 | **59 (失败)** | 100 | 0.01865 | 0.006099 | **精确归因：59 次反转全部来自末层 L3** |
| `dec_attn_proj` | `late234_enc_all` + Dec 全 4 层 Attn 投影 | 53.28 | 62.80 | **0** | 58 | 0.00677 | 0.001913 | 通过，但 L3 Attn 致压死区偏高 |
| **`late34_enc_all_dec0_ffn_dec012_attn`** | **Stage 3+4 + Enc 全部 + Dec L0 FFN + Dec L0–L2 Attn（严格保护 Stage 2 与 Dec L3）** | **60.27** | **62.22** | **0** | **9** | **0.00290** | **0.000908** | **高精度双达标最优（<65 ms & <65 MiB）** |
| **`late234_enc_all_dec01_ffn`** | **Stage 2+3+4 + Enc 全部 + Dec L0–L1 FFN（保护 Dec L2–L3）** | **53.92** | **63.31** | **0** | **11** | **0.00489** | **0.001496** | **速度均衡双达标最优（-37.6% 延迟）** |
| **`late234_enc_all_dec012_ffn`** | **Stage 2+3+4 + Enc 全部 + Dec L0–L2 FFN（保护 Dec L3）** | **53.36** | **60.17** | **0** | **9** | 0.00677 | 0.001884 | **极速极省双达标最优（60.17 MiB）** |

**核心科学发现与双目标达成**：
1. **单层精准归因**：4 层 Decoder 的逐层单点消融证明，Round 1 中全部 59 次灾难性转向反转**100% 源于紧邻动作输出头 `action_Add` 的末层 `decoder.layers.3`**，而 `decoder.layers.0..2` 单独或组合量化均可维持 406/406 非死区帧零反转；
2. **同时突破 `<65 ms` 与 `<65 MiB` 目标**：严格保护 `decoder.layers.3` 为 BF16 后，我们得到三条完整帕累托前沿：
   - **高精度双达标 (`late34_enc_all_dec0_ffn_dec012_attn`)**：前向 **59.94–60.27 ms**、ION **62.22 MiB**（模型 60.65 MiB）、0 反转、转向 P99 仅 **0.00290**、Chunk RMSE 仅 **0.000908**；
   - **速度/显存极限双达标 (`late234_enc_all_dec01_ffn` / `late234_enc_all_dec012_ffn`)**：前向压至 **53.00–53.92 ms**（较 BF16 **-38.7%**）、ION 压至 **60.17–63.31 MiB**（较 BF16 **-37.9%**）、0 反转且官方双帧左右转全部准确命中。
3. **融合预处理 (`--fuse_preprocess RGB_PACKED uint8`) 边界验证**：实测将 ImageNet 归一化融合进模型首层可将输入带宽减至 1/4（`copy_in_ms` 0.62 → 0.16 ms，ION 再降 0.43 MiB，流水线达 **18.41 FPS**），但因 CV181x 编译器将融合归一化表量化为 INT8，使官方弱右转样例 `frame_000227` 的转向幅值从 `-0.005805` 缩至 `-0.004883`（落入 `0.005` 死区边界）。因此在默认控制链路中保留 FP32 查表输入以确保弱转向灵敏度，并将 `uint8` 融合接口兼容留存于 `act_e2e_infer.c`。

---

## 4. 端到端纯 C 流水线与系统级优化

### 4.1 零 Python 依赖端到端引擎与 Q15 定点视觉预处理 (`src/act_e2e_infer.c`)

1. **JPEG 解码**：嵌入单头文件 Public Domain/MIT 协议的 `stb_image.h`（开启 `STBI_ONLY_JPEG` / `STBI_NO_LINEAR` / `STBI_NO_HDR` 裁剪，strip 后整个可执行文件仅 **54.2 KiB**）。
2. **与 PIL 数值对齐的抗锯齿双线性缩放**：核对官方 `frame_000000.npz` / `frame_000227.npz` 发现官方预处理等价于 `PIL.Image.resize((224, 224), Image.BILINEAR)`（带 `filterscale = max(1, in/out)` 抗锯齿三角核）+ `/255.0` + ImageNet `(x - mean) / std`。我们在纯 C 中实现了完全等价的两遍可分离三角核重采样。
3. **C906 CPU 预处理定点、缓存复用与访存特化加速（v1 → v2）**：
   - **v1（Q15 定点 + LUT）**：将双精度浮点重采样重写为 Q15 定点整数乘加（`int32_t`, `scale = 32768`）+ 3×256 项 ImageNet `float` LUT，Buildroot 预处理从 **60.6–61.9 ms** 降至 **25.1–42.6 ms**（`MAE = 0.00037`）。
   - **v2（缓存暂存 + 系数复用 + `count=2/3/4` 行序特化）**：针对实板剖析进一步发现三处可消除开销：① 每帧重复 5 次 `malloc/free`、重算双精度缩放核与重建 LUT；② Pass 2 垂直缩放按 `stride = 672 B` 列向跳读且直接向相距 200 KB 的三个 ION 平面逐 `float` 散写（在 StarryOS 非缓存 ION 映射下尤为致命）；③ 未拆分 JPEG 软件解码与真实视觉缩放耗时。v2 将系数表与 LUT 跨帧缓存、用 `restrict` 行指针按 `count = 2/3/4` 展开为 L1D 顺序扫行、先写普通可缓存堆内存再一次连续 64 位 `memcpy` 写入 ION 缓冲（并支持 `/proc/ion` 与 StarryOS `/proc/meminfo2` 直接读取 DMA 字节数）。
   - **v2 实板收益（Buildroot，见 [evidence/buildroot-e2e-v2.log](../evidence/buildroot-e2e-v2.log)）**：与 v1 输出**逐字节一致（`ACT_E2E_V2_BITEXACT_VS_V1_MATCH`）**，总预处理稳态降至 **21.65–21.86 ms**，其中磁盘 JPEG 解码 `decode_ms = 11.82–11.91 ms`、纯视觉缩放与归一化 **`resize_norm_ms = 9.16–9.32 ms`**（真实摄像头 RGB 链路下仅 ~9.2 ms）、连续拷贝入 ION `copy_in_ms = 0.62 ms`。
4. **双缓冲 CPU/TPU 异步重叠流水线（`--pipeline`，实板 18.17 FPS）**：
   - 实测 CVIRuntime 1.4.0 在 CV181x 上的单线程 `CVI_NN_ForwardAsync` / `CVI_NN_ForwardWait` 接口返回错误不可用；我们在 `act_e2e_infer.c` 中实现了 2-slot `pthread` 信号量双缓冲重叠模式（`--pipeline`）：主线程阻塞等待 TPU 硬件执行第 $t$ 帧（53–60 ms）期间，C906 CPU 后台线程并行完成第 $t+1$ 帧的 JPEG 解码 + Q15 缩放 + 归一化并写入可缓存暂存区，彻底隐藏 21.7 ms 预处理延迟（20 帧连续流中稳态预处理等待为 **0 ms**，含首帧冷启摊销仅 `1.05–1.09 ms`）。
   - **Buildroot 20 帧连续流实测**（全部通过 `ACT_E2E_PIPELINE_BITEXACT_VS_SERIAL_MATCH` 与 `ion_bytes_after_cleanup=0`）：
     - `late34_encoder_ffn`（R1）：串行 85.21 ms → 流水线 **65.50 ms（15.27 FPS）**；
     - `late34_enc_all_dec0_ffn_dec012_attn`（R2 高精度双达标，62.22 MiB ION）：串行 81.80 ms → 流水线 **61.88 ms（16.16 FPS，P50 60.79 ms）**；
     - `late234_enc_all_dec01_ffn`（R2 速度均衡双达标，63.31 MiB ION）：串行 75.40 ms → 流水线 **55.61 ms（17.98 FPS，P50 54.47 ms）**；
     - `late234_enc_all_dec012_ffn`（R2 极速极省双达标，60.17 MiB ION）：串行 74.76 ms → 流水线 **55.03 ms（18.17 FPS，P50 53.90 ms）**。
5. **状态归一化与动作反归一化**：动态解析 `reference_params.json`，输入原始状态 `[left_vel, right_vel]` 按 $2 \cdot \frac{x - q_{01}}{q_{99} - q_{01}} - 1$ 归一化；推理输出 `[8, 3]` 先 `memcpy` 至栈缓冲再按 $q_{01} + \frac{y + 1}{2}(q_{99} - q_{01})$ 反归一化，计算 `turn_delta = right_vel - left_vel` 并以 $\tau = 0.005$ 输出 `LEFT` / `RIGHT` / `STRAIGHT`。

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

### 5.3 StarryOS 10.0.0 vs Buildroot 5.10.4 实板完整数据对照（v1 & v2 双轮实测）

完整原始日志见 [evidence/starry-e2e-v2.log](../evidence/starry-e2e-v2.log)、[evidence/buildroot-e2e-v2.log](../evidence/buildroot-e2e-v2.log) 与 [evidence/starry-e2e.log](../evidence/starry-e2e.log)：

| 指标 | StarryOS · `stage7` (R1 v1) | StarryOS · `late34_encoder_ffn` (R1 v2) | **StarryOS · `late34_enc_all_dec0_ffn_dec012_attn` (R2 高精度)** | **StarryOS · `late234_enc_all_dec01_ffn` (R2 速度均衡)** | **StarryOS · `late234_enc_all_dec012_ffn` (R2 极速极省)** | Buildroot 同最优模型 (`late234_enc_all_dec012_ffn` v2) |
|---|---:|---:|---:|---:|---:|---:|
| 操作系统 | StarryOS 10.0.0 | StarryOS 10.0.0 | **StarryOS 10.0.0** | **StarryOS 10.0.0** | **StarryOS 10.0.0** | Linux 5.10.4-tag- |
| 可执行文件大小 | 55,520 B | 67,880 B | **67,880 B** | **67,880 B** | **67,880 B** | 67,880 B |
| 模型文件大小 | 91,439,160 B | 76,090,128 B | **63,601,160 B** | **64,726,304 B** | **61,437,576 B** | 61,437,576 B |
| 模型冷加载耗时（热加载） | 26,190.6 ms | 21,376.3 ms | **17,575.3 ms**（9,904 ms） | **17,974.5 ms**（16,213 ms） | **17,000.1 ms**（14,042 ms） | 5,492.6 ms |
| 稳态预处理 (`decode`+`resize`+`copy`) | 78.9–119.9 ms | 52.61 ms (34.4+**11.0**+6.6) | **52.38 ms** (34.2+**11.1**+6.6) | **53.36 ms** (35.2+**11.2**+6.6) | **53.04 ms** (34.6+**11.4**+7.1) | 21.75 ms (11.9+9.3+0.62) |
| **TPU 前向均值 / P95** | 80.06 / 80.21 ms | 66.85 / 67.12 ms | **63.13 / 63.22 ms** (`<65`) | **56.74 / 56.97 ms** (`<60`) | **56.05 / 56.39 ms** (`<57`) | 53.00 / 53.01 ms |
| 端到端耗时（串行稳态） | 159.0–200.0 ms | 119.62 ms | **115.63 ms** | **110.27 ms** | **109.19 ms** | 74.76 ms |
| 端到端耗时（`--pipeline` 20 帧） | — | 138.22 ms (7.23 FPS) | **113.32 ms (8.82 FPS)** | **111.83 ms (8.94 FPS)** | **107.38 ms (9.31 FPS)** | **55.03 ms (18.17 FPS)** |
| 进程峰值 RSS（串行） | 2,788 KiB | 3,828 KiB | **3,948 KiB** | **3,880 KiB** | **3,884 KiB** | 4,224 KiB |
| **精确 DMA / ION 增量** | 97.07 MiB (`MemAvail` Δ) | 74.14 MiB (`77,746,176 B`) | **62.22 MiB** (`65,245,184 B`) | **63.31 MiB** (`66,383,872 B`) | **60.17 MiB** (`63,094,784 B`) | 60.17 MiB (`63,094,784 B`) |
| **退出后 DMA / ION 释放核验** | 残留 123 KiB | **`starry_dma_retained = 0 B`** | **`starry_dma_retained = 0 B`** | **`starry_dma_retained = 0 B`** | **`starry_dma_retained = 0 B`** | `ion_after = 0 B` |
| `frame_000000` (FP32 `+0.009020 LEFT`) | `+0.008691` **LEFT** | `+0.008691` **LEFT** | **`+0.008691` LEFT** | **`+0.010742` LEFT** | **`+0.010254` LEFT** | `+0.010254` **LEFT** |
| `frame_000227` (FP32 `-0.005805 RIGHT`) | `-0.005762` **RIGHT** | `-0.005762` **RIGHT** | **`-0.006250` RIGHT** | **`-0.005078` RIGHT** | **`-0.005273` RIGHT** | `-0.005273` **RIGHT** |
| 跨 OS 输出二进制一致性 | 逐字节一致 (`cmp` 0) | 逐字节一致 (`cmp` 0) | **串行 & 流水线均逐字节一致** | **串行 & 流水线均逐字节一致** | **串行 & 流水线均逐字节一致** | 基准 |

### 5.4 StarryOS 内核级性能瓶颈精确归因与补丁集

通过对照同一二进制、同一模型在 StarryOS 10.0.0 与 Buildroot 5.10.4 上的实测数据，并深入审查 `rcore-os/tgoskits`（commit `93ad9be`）源码及板级 DTB（`licheerv-nano-sg2002.dtb` vs Buildroot `linux-live.dtb`），我们彻底坐实了此前所有系统级差距的内核代码根因：

1. **TPU 纯前向高度接近 Linux**：`stage7`（80.06 vs 76.90 ms，+3.16 ms）与 `late34_encoder_ffn`（66.84 vs 63.55 ms，+3.29 ms）的差异高度稳定在 ~3.2 ms，说明 StarryOS `/dev/cvi-tpu0` 的提交与中断等待路径已非常高效。
2. **实板拆分计时直接证伪“CPU 降频猜想”，并实证非缓存 `/dev/ion` 映射 11× 写入惩罚**：
   - 在 `starry-e2e-v2.log` 中，StarryOS 上运行于普通可缓存堆内存的纯 CPU 视觉缩放与归一化 **`resize_norm_ms` 仅为 `11.04–11.35 ms`**，与 Buildroot（`9.16–9.32 ms`）几乎持平，证明 C906 CPU 算力在 StarryOS 下完全正常；
   - 然而将同样的 602 KB NCHW 缓冲 `memcpy` 写入 `/dev/ion` 时，Buildroot 仅需 **`0.62 ms`**（~970 MB/s），而 StarryOS 需 **`6.56–7.18 ms`**（~85 MB/s，**慢 11×**），且读 24 个 `float` 后处理慢 4.5×（`0.020 vs 0.005 ms`）——与我们在内核源码定位的 `DeviceMmap::Physical(..., None)` 非缓存映射根因（源于 `drivers/tpu/sg2002-tpu/src/tpu/device.rs:341-371` 的 `cache_flush_paddr` / `cache_invalidate_paddr` 仅为 `fence iorw, iorw` 空桩，未接入 `components/axcpu/src/arch/riscv64/cache.rs:35` 已实现的 C906 `th.dcache.cpa` / `th.dcache.cipa`）形成完美硬件闭环！
3. **单核调度与 TPU 等待轮询对多线程重叠的影响**：
   - Buildroot 下 `--pipeline` 将 21.7 ms 预处理几乎 100% 隐藏在 53.0 ms TPU 前向之后（`mean_wait_pre_ms = 1.09 ms`，稳态 **18.17 FPS**）；
   - StarryOS 下同一 `--pipeline` 仅获得部分重叠（`late234_enc_all_dec012_ffn` 从 109.19 ms 降至 **107.38 ms / 9.31 FPS**，`mean_wait_pre_ms = 33.8 ms`、`mean_copy_ms = 16.3 ms`）。核查 `drivers/tpu/sg2002-tpu/src/tpu/device.rs:274-306` 发现，StarryOS TPU 驱动在 `wait_irq` 路径采用周期唤醒轮询（`wait_irq_blocking(WAIT_POLL_INTERVAL_US)` + MMIO 兜底），在单核 C906 上与后台预处理线程的 VFS/ext4 小块读盘（`decode_ms = 34.6 ms`）产生 CPU 与内核锁竞争；若在实车链路跳过磁盘 JPEG 解码、直接输入摄像头 RGB 帧，未改内核的 StarryOS 稳态端到端为 `11.35 + 7.10 + 56.13 =` **`74.6 ms`（~13.4 FPS）**。
4. **StarryOS 三联内核补丁实板编译与两阶段闭环验收（[patches/](../patches/README.md)、[evidence/starry-e2e-patched.log](../evidence/starry-e2e-patched.log) & [evidence/starry-e2e-v3.log](../evidence/starry-e2e-v3.log)）**：
   - 基于 `rcore-os/tgoskits` (`93ad9be`) 实现了三份依次干净合入、零编译警告（`-D warnings`）的内核补丁：
     - **补丁 0001**（`0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch`）：保留 `ION_FLAG_CACHED (1)`，修复 `file/ion.rs`、`pseudofs/dev/ion/device.rs` 与 `syscall/mm/mmap.rs`（`IonBufferFile` 快速路径强制 `UNCACHED`），挂载 `Some(Arc<IonBuffer>)` 锚定 VMA 生命周期，并在 `pseudofs/dev/tpu/device.rs` 中经 `phys_ram_ranges()` 校验后调用 `ax_hal::mem::dcache_range` 执行平头哥 C906 `th.dcache` 维护；
     - **补丁 0002**（`0002-starryos-proc-ion-observability.patch`）：新增 `IonBufferManager::stats()` 与 `/proc/ion`；
     - **补丁 0003**（`0003-sg2002-tpu-adaptive-irq-wait-and-proc-tpu.patch`）：针对 `drivers/tpu/sg2002-tpu/src/tpu/device.rs` 将 `WAIT_POLL_INTERVAL_US` 固定为 `100 µs`（10 kHz，单帧触发 ~560 次定时器打断与上下文切换）的根因，在确认外部 IRQ 活跃（`irq_handler_hits > 0`）后自适应切换至 `250 ms` 纯中断阻塞等待，并注册 `/proc/tpu` 观测硬件中断命中次数。
   - **SG2002 真机三阶段实测成果（原版 → 补丁 0001+0002 → 补丁 0001+0002+0003 + v3 单次 `read()` 运行时）**：
     - **拷贝速度完全追平 Linux（11.4× 提速）**：`copy_in_ms` 从 `7.10 ms` 降至 **`0.624–0.628 ms`**（Buildroot 为 `0.62 ms`）；
     - **纯 TPU 前向再降 2.5–2.8 ms，逼近 Linux 98.8%**：全部 4 个模型与 Linux 差距从 `~3.2 ms` 压至 **`0.63–0.69 ms`**（`late34_encoder_ffn` `64.20 ms` 亦击穿 `<65 ms`；`late34_enc_all_dec0_ffn_dec012_attn` `60.63 ms`；`late234_enc_all_dec012_ffn` `53.66 ms`）；
     - **单核 `--pipeline` 吞吐飙升至 `16.24 FPS`（+74.4%）**：`/proc/tpu` 实证 **`irq_hits:180 poll_hits:0`**（100% 硬件外部中断），`mean_wait_pre_ms` 从 `40.28 ms` 坍缩至 **`3.17–3.60 ms`**（11× 降低），`late34_enc_all_dec0_ffn_dec012_attn` 达 **`14.93 FPS`（`66.97 ms/帧`，Linux 92.4%）**，`late234_enc_all_dec012_ffn` 达 **`16.24 FPS`（`61.59 ms/帧`，p50 `57.80 ms`，Linux 89.4%）**；
     - **v3 单次 `read()` 精确拆分归因**：实测 `io_ms = 0.62 ms`、`jpeg_ms = 34.0 ms`，明确剩余延迟全在纯内存 JPEG 软解（而非磁盘 I/O），且已几乎全部被 54–61 ms TPU 前向隐藏；
     - **100% DMA 缓存一致与零泄漏**：全部 8/8 组输出通过 `BITEXACT_MATCH`（`cmp` 0），`/proc/ion` 占用与 Linux debugfs 逐字节相等，退出后 `ion_bytes_after_cleanup=0` 且 `starry_dma_retained_bytes=0`。

> **实测边界诚实说明**：本项目同时保留未打补丁 StarryOS 10.0.0 官方镜像日志（[evidence/starry-e2e-v2.log](../evidence/starry-e2e-v2.log)）、补丁 0001+0002 日志（[evidence/starry-e2e-patched.log](../evidence/starry-e2e-patched.log)）与三联补丁 v3 日志（[evidence/starry-e2e-v3.log](../evidence/starry-e2e-v3.log)），全部为 SG2002 真机实测数据；开发板原版 `starry-act.fit`、`/boot/boot.sd` 与 `/boot/fip.bin` 全程未改动。

---

## 6. 结论与后续演进方向

本项目在国产操作系统 StarryOS 10.0.0 与 SG2002 硬件平台上完成了 ACT 模型的纯 C 端到端 TPU 适配与全栈优化：
- **功能完整与跨 OS 一致**：纯 C 零 Python 程序（v3 strip 后 **62.3 KiB**）在 StarryOS 10.0.0（原版与三联内核补丁版）及 Buildroot 上跑通原始 320×240 JPEG + 原始机器人状态到转向决策闭环，输出逐字节一致、与 PyTorch FP32 方向完全一致；
- **量化同时突破 `<65 ms` 与 `<65 MiB` 且 0 反转**：通过 21 组两轮混合精度消融精确归因 Decoder 末层 `layers.3` 为 59 次反转唯一根因，构建出 `late34_enc_all_dec0_ffn_dec012_attn`（**59.94–60.63 ms / 62.22 MiB ION / 0 反转 / P99 0.00290 / RMSE 0.000908**）与 `late234_enc_all_dec01_ffn` / `late234_enc_all_dec012_ffn`（**53.00–54.19 ms / 60.17–63.31 MiB ION / 0 反转**）；
- **OS 内核三联补丁真机闭环，StarryOS 实时吞吐直追 Linux**：除规避 `PageCache`/DMA 连续页竞争 `ENOMEM` 外，打通 `ION_FLAG_CACHED` + `mmap.rs` + C906 `dcache_range` + VMA 锚点 + `/proc/ion` + 自适应 TPU 外部中断阻塞等待 + `/proc/tpu` 全链路，在 SG2002 真机将 StarryOS `copy_in_ms` 提速 **11.4×**（`7.10 → 0.625 ms`）、TPU 前向逼近 Linux **98.8%**（仅差 `0.63–0.69 ms`）、端到端 20 帧流水线从 `9.31 FPS` 跃升至 **`16.24 FPS`（+74.4%，达 Linux `18.17 FPS` 的 89.4%）**，且 8/8 组输出逐字节一致、0 字节内存泄漏。

**后续工作**：
1. 将已完成 SG2002 真机全量验收的三份内核补丁（[0001](../patches/0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch)、[0002](../patches/0002-starryos-proc-ion-observability.patch)、[0003](../patches/0003-sg2002-tpu-adaptive-irq-wait-and-proc-tpu.patch)）正式向上游 `rcore-os/tgoskits` 提交 PR；
2. 借鉴 DeepStream 零拷贝管线架构，在 StarryOS 内核为 `/dev/ion` 实现独立 Carveout 预留堆（对齐 DTB `ion-region` `0x6900000` / 105 MiB），移植 Buildroot 已验通的硬件 VPSS/VDEC → TPU 零拷贝链路，消除剩余 34 ms CPU JPEG 软解并接入真实摄像头与 50 Hz Action Chunking 底盘控制闭环。

---

*外部代码来源、开源协议、自研增量及 AI 辅助使用声明详见 [THIRD_PARTY_LICENSES.md](../THIRD_PARTY_LICENSES.md)；全部模型与二进制 SHA-256 摘要见 [evidence/SHA256SUMS.txt](../evidence/SHA256SUMS.txt)。*
