# 面向国产操作系统 StarryOS 的 ACT 模型 SG2002 TPU 适配与实时推理优化

2026 全国大学生计算机系统能力大赛 · 操作系统设计赛（中西部与华南区域赛 · OS 功能挑战 · 任务一「优秀难度」）。

本项目面向 **Sipeed LicheeRV Nano (Sophgo SG2002 / CV181x, RISC-V C906 + 1 TOPS TPU, 256 MiB DDR)** 硬件平台，在国产 Rust 宏内核操作系统 **StarryOS 10.0.0** 上实现了具身智能 **ACT (Action Chunking with Transformers)** 策略模型的纯 C 零 Python 依赖端到端 TPU 推理闭环，并结合 TPU PMU 逐层剖析、靶向混合精度量化、Q15 定点视觉预处理、双缓冲预取流水线、硬件 VPSS 零拷贝探索及 StarryOS 页缓存/DMA 内存调度排查，完成了全链路性能优化与实板验收。

---

## 核心实板成果一览

### 1. StarryOS 10.0.0 与 Buildroot Linux 端到端实板对比（原始 320×240 JPEG + 原始状态 `[0.0, 0.0]` → 转向决策）

同一纯 C 零 Python 引擎 `act_e2e_infer`（v1 strip 后 **54.2 KiB**；v2 含缓存暂存与双缓冲流水线 **66.3 KiB**；v3 启用 `STBI_NO_STDIO` 复用缓冲单次 `read()` 精简至 **62.3 KiB**）已在 **StarryOS 10.0.0 原版**、**StarryOS 10.0.0 三联内核补丁版（`ION_FLAG_CACHED` + C906 dcache + 自适应 TPU 外部中断阻塞等待 + `/proc/ion` + `/proc/tpu`）** 与 **Buildroot Linux 5.10.4** 实板完成全量逐字节一致验收（详见 [evidence/starry-e2e-v3.log](evidence/starry-e2e-v3.log)、[evidence/starry-e2e-patched.log](evidence/starry-e2e-patched.log)、[evidence/starry-e2e-v2.log](evidence/starry-e2e-v2.log) 与 [evidence/buildroot-e2e-v2.log](evidence/buildroot-e2e-v2.log)）：

| 操作系统与模型 | 模型大小 | 冷加载耗时 | 稳态预处理 (`decode`+`resize`+`copy`) | TPU 前向 (均值 / P95) | 端到端 (串行 / `--pipeline` 20 帧) | 精确 DMA / ION 占用（清理后残留） | `frame_000000` / `frame_000227` 转向 |
|---|---:|---:|---:|---:|---:|---:|---|
| Buildroot · 全 BF16（基线） | 95.30 MiB | ~8.5 s | — | 86.47 ms | — | 96.88 MiB ION (`0 B`) | 回归基线 |
| Buildroot · R1 最优 (`late34_encoder_ffn`, v2) | 72.56 MiB | 6.80 s | 21.65 ms (11.9+9.2+0.6) | 63.55 / 63.57 ms | 85.21 ms / **65.50 ms (15.27 FPS)** | 74.14 MiB ION (`0 B`) | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |
| Buildroot · R2 高精度双达标 (`late34_enc_all_dec0_ffn_dec012_attn`, v2) | **60.65 MiB** | **5.68 s** | 21.74 ms (11.8+9.3+0.6) | **59.94 / 59.96 ms** | 81.80 ms / **61.88 ms (16.16 FPS)** | **62.22 MiB ION** (`0 B`) | **LEFT** (`+0.008691`) / **RIGHT** (`-0.006250`) |
| Buildroot · R2 速度均衡双达标 (`late234_enc_all_dec01_ffn`, v2) | **61.73 MiB** | **5.78 s** | 21.77 ms (11.9+9.2+0.6) | **53.56 / 53.59 ms** | 75.40 ms / **55.61 ms (17.98 FPS)** | **63.31 MiB ION** (`0 B`) | **LEFT** (`+0.010742`) / **RIGHT** (`-0.005078`) |
| Buildroot · R2 极速极省双达标 (`late234_enc_all_dec012_ffn`, v2) | **58.59 MiB** | **5.49 s** | 21.75 ms (11.9+9.3+0.6) | **53.00 / 53.01 ms** | 74.76 ms / **55.03 ms (18.17 FPS)** | **60.17 MiB ION** (`0 B`) | **LEFT** (`+0.010254`) / **RIGHT** (`-0.005273`) |
| StarryOS 10.0.0 原版 · Stage 4 INT8 (`stage7`, v1 基线) | 87.20 MiB | 26.19 s | 78.9–119.9 ms | 80.06 / 80.21 ms | 159.0–200.0 ms / — | 97.07 MiB (`MemAvail` Δ) | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |
| StarryOS 10.0.0 原版 · R2 极速极省 (`late234_enc_all_dec012_ffn`, v2) | 58.59 MiB | 17.00 s | 53.04 ms (34.6+11.4+7.1) | 56.05 / 56.39 ms | 109.19 ms / 107.38 ms (9.31 FPS) | 60.17 MiB DMA (`0 B`) | **LEFT** (`+0.010254`) / **RIGHT** (`-0.005273`) |
| **StarryOS 10.0.0 补丁版 v3 · R1 最优 (`late34_encoder_ffn`)** | 72.56 MiB | 21.68 s | **46.11 ms** (34.2+11.3+**0.63**) | **64.20 / 64.22 ms** (`<65`!) | **110.33 ms** / **85.14 ms (11.75 FPS, +62.5%)** | **74.14 MiB `/proc/ion`** (**`0 B`**) | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |
| **StarryOS 10.0.0 补丁版 v3 · R2 高精度双达标 (`late34_enc_all_dec0_ffn_dec012_attn`)** | **60.65 MiB** | **17.80 s** (热 9.7 s) | **46.12 ms** (34.3+11.2+**0.63**) | **60.63 / 60.72 ms** (差 Linux 0.69 ms!) | **106.76 ms** / **66.97 ms (14.93 FPS!)** | **62.22 MiB `/proc/ion`** (**`0 B`**) | **LEFT** (`+0.008691`) / **RIGHT** (`-0.006250`) |
| **StarryOS 10.0.0 补丁版 v3 · R2 速度均衡双达标 (`late234_enc_all_dec01_ffn`)** | **61.73 MiB** | **18.22 s** | **46.82 ms** (35.0+11.2+**0.62**) | **54.19 / 54.25 ms** (差 Linux 0.63 ms!) | **101.03 ms** / **64.55 ms (15.49 FPS!)** | **63.31 MiB `/proc/ion`** (**`0 B`**) | **LEFT** (`+0.010742`) / **RIGHT** (`-0.005078`) |
| **StarryOS 10.0.0 补丁版 v3 · R2 极速极省双达标 (`late234_enc_all_dec012_ffn`)** | **58.59 MiB** | **17.27 s** (热 14.1 s) | **46.51 ms** (34.6+11.3+**0.63**) | **53.66 / 53.68 ms** (差 Linux 0.66 ms!) | **100.18 ms** / **61.59 ms (16.24 FPS!)** | **60.17 MiB `/proc/ion`** (**`0 B`**) | **LEFT** (`+0.010254`) / **RIGHT** (`-0.005273`) |

> **关键实板突破（StarryOS 10.0.0 原版 → 三联内核补丁版 v3）**：
> 1. **补丁 0001 + 0002（可缓存 ION + C906 dcache + `/proc/ion`）**：实板将 `copy_in_ms` 从 `7.10 ms` 暴降至 **`0.624 ms`（11.4× 提速，精确追平 Linux `0.62 ms`）**，`/proc/ion` 占用与 Linux debugfs 逐字节一致且退出归零（`0 B`）；
> 2. **补丁 0003（自适应 TPU 外部中断阻塞等待 + `/proc/tpu`）**：消除 `WAIT_POLL_INTERVAL_US = 100 µs`（10 kHz）定时器高频打断后，实板测得 **`irq_hits:180 poll_hits:0`**（100% 硬件外部中断），**全部 4 个模型 TPU 前向再降 2.5–2.8 ms（仅差 Linux `0.63–0.69 ms`，达 Linux 原生 TPU 速度的 98.8%！）**，单核 `--pipeline` 的 `mean_wait_pre_ms` 从 `40.3 ms` 骤降至 **`3.17–3.60 ms`**，StarryOS 原始 320×240 JPEG 端到端吞吐一举飙升至 **`16.24 FPS`（`61.59 ms/帧`，p50 `57.80 ms`，相对原版 `9.31 FPS` 提速 +74.4%，达到 Buildroot Linux `18.17 FPS` 的 89.4%！）**，8/8 组输出 100% 逐字节一致（`cmp` 0）。

### 2. 精度与控制安全性（602 帧 Holdout 回归 + 官方左右转样例）

- **官方双帧端到端核对 PyTorch FP32**（死区阈值 $\tau = 0.005$，转向差定义 `turn_delta = right_vel - left_vel`）：
  - `frame_000000.jpg`（左转）：PyTorch FP32 `+0.009020 (LEFT)` vs `late34_encoder_ffn` / `late34_enc_all_dec0_ffn_dec012_attn` `+0.008691 (LEFT)`（误差 `0.000329`）。
  - `frame_000227.jpg`（右转）：PyTorch FP32 `-0.005805 (RIGHT)` vs `late34_encoder_ffn` `-0.005762 (RIGHT)`（误差 `0.000043`） / `late34_enc_all_dec0_ffn_dec012_attn` `-0.006250 (RIGHT)`（误差 `0.000445`）。
- **602 帧 Holdout 控制门禁**（两轮共 21 组消融，详见 [evidence/targeted-comparison.json](evidence/targeted-comparison.json) 与 [evidence/round2-comparison.json](evidence/round2-comparison.json)）：
  - 逐层消融证实 Decoder 的 59 次反转**100% 来自末层 `decoder.layers.3`**；保护 `decoder.layers.3` 为 BF16 后：
  - `late34_enc_all_dec0_ffn_dec012_attn`：**59.94–60.27 ms / 62.22 MiB ION**（双双突破 `<65 ms` 与 `<65 MiB`），406 个非死区帧 **0 反转**，首步转向 P99 误差 **0.00290**，Chunk RMSE **0.000908**；
  - `late234_enc_all_dec01_ffn` / `late234_enc_all_dec012_ffn`：**53.00–53.92 ms / 60.17–63.31 MiB ION**，406 个非死区帧 **0 反转**，流水线稳态达 **17.98–18.17 FPS**。

---

## 仓库目录结构

```text
.
├── README.md                          # 项目总览与快速复现说明
├── THIRD_PARTY_LICENSES.md            # 外部代码/模型授权、自研增量与 AI 使用声明
├── docs/
│   └── DESIGN_AND_IMPLEMENTATION.md   # 完整设计与实现文档（架构、PMU、量化、OS 内核定位）
├── src/
│   ├── act_e2e_infer.c                # StarryOS / Buildroot 纯 C 端到端推理主程序
│   ├── act_packed_bench.c             # 666 帧顺序打包 + 双缓冲预取基准程序
│   ├── vpss_probe.c / vpss_probe.h    # Buildroot 硬件 VPSS -> TPU 物理地址零拷贝探针
│   ├── Makefile                       # 可移植 RISC-V musl 交叉编译脚本
│   └── third_party/
│       ├── stb_image.h                # MIT/Public Domain 单头文件 JPEG 解码器
│       └── cviruntime/                # Sophgo CVIRuntime C 头文件
├── model-build/
│   ├── compile_targeted_models.py     # 靶向混合精度量化表生成与 TPU-MLIR 编译脚本
│   ├── make_backbone_qtable.py        # Backbone Stage 4 INT8 量化表脚本
│   ├── prepare_calibration.py         # 7 区间有符号转向分层校准集筛选（64 帧）
│   ├── generate_fp32_reference.py     # 666 帧 PyTorch FP32 黄金参考生成脚本
│   ├── evaluate_actions.py            # 动作反归一化、转向门禁与误差评估脚本
│   ├── summarize_pmu.py               # CV181x TPU PMU 分层与描述符耗时归因脚本
│   └── reference_params.json          # Proj57 归一化分位数与 ImageNet 均值方差
├── patches/
│   ├── README.md                                            # StarryOS 内核瓶颈定位与三联补丁实板验收说明
│   ├── 0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch # C906 dcache 刷/失效 + 可缓存 ION mmap + VMA 锚点
│   ├── 0002-starryos-proc-ion-observability.patch           # StarryOS /proc/ion 实时内存统计接口
│   └── 0003-sg2002-tpu-adaptive-irq-wait-and-proc-tpu.patch # 自适应 TPU 外部中断阻塞等待 + /proc/tpu（16.24 FPS！）
├── scripts/
│   ├── run_starry_e2e.sh              # StarryOS / Buildroot R1 验收入口
│   ├── run_starry_e2e_v2.sh           # StarryOS / Buildroot R2 双达标模型 + 流水线验收入口
│   ├── uEnv-e2e.txt / uEnv-e2e-v2.txt # U-Boot 一次性 StarryOS FIT 安全引导配置
│   ├── run_targeted_on_board.sh       # 666 帧靶向混合精度板上回归脚本
│   ├── run_stage7_on_board.sh         # 666 帧 Stage 4 板上回归脚本
│   └── pack_fixtures.sh               # 连续打包张量语料生成脚本
└── evidence/
    ├── starry-e2e.log                 # StarryOS 10.0.0 R1 (v1) 双模型端到端实板完整日志
    ├── starry-e2e-v2.log              # StarryOS 10.0.0 原版 R2 (v2) 四模型串行+20帧流水线+DMA归零实板日志
    ├── starry-e2e-patched.log         # StarryOS 10.0.0 补丁 0001+0002 (ION_FLAG_CACHED+C906 dcache+/proc/ion) 实板日志
    ├── starry-e2e-v3.log              # StarryOS 10.0.0 补丁 0001+0002+0003 (自适应 IRQ 等待 16.24 FPS + /proc/tpu) 实板日志
    ├── buildroot-e2e-smoke.log        # Buildroot Linux R1 烟测日志
    ├── buildroot-e2e-v2.log           # Buildroot Linux R2 双达标模型与 18.17 FPS 流水线实板日志
    ├── starry-stage7.log              # 早期 StarryOS 静态基线实测日志
    ├── vpss-probe.log                 # Buildroot VPSS 硬件零拷贝实测日志
    ├── pmu-summary.json               # BF16 TPU PMU 剖析汇总
    ├── targeted-comparison.json       # Round 1 (8 组) 602 帧 Holdout 对比汇总
    ├── round2-comparison.json         # Round 2 (13 组) 逐层消融与双达标帕累托汇总
    ├── provenance.json                # 上游权重/提交/输入语料溯源清单
    └── SHA256SUMS.txt                 # 实板二进制、模型与样例 SHA-256 清单
```

---

## 快速构建与复现步骤

### 1. 交叉编译端到端推理程序

需准备 Xuantie `riscv64-unknown-linux-musl-gcc` 工具链及 Sophgo `libcviruntime.so` 运行时库目录：

```sh
cd src
make CROSS_COMPILE=/path/to/riscv64-unknown-linux-musl- \
     SDK_LIB=/path/to/cviruntime/lib \
     strip
```

生成精简可执行文件 `src/act_e2e_infer`（约 54.2 KiB）。

### 2. 构建混合精度 `.cvimodel`（在 TPU-MLIR 环境中）

```sh
# 1) 生成 64 帧 7 区间有符号转向分层校准集
python3 model-build/prepare_calibration.py all_board_inputs.tar.gz pytorch-all.f32 model-build/reference_params.json ./calib_out

# 2) 使用 TPU-MLIR run_calibration 生成校准表后，编译靶向混合精度模型
python3 model-build/compile_targeted_models.py /path/to/tpu-venv/bin /path/to/tpu-build ./act_cali_table ./targeted_out late34_encoder_ffn
```

### 3. 在 Buildroot / StarryOS 上运行端到端推理

```sh
# 单次模型加载连续推理官方左转/右转原始 JPEG 与原始状态 [0.0, 0.0]
LD_LIBRARY_PATH=/path/to/starry-prep/lib ./act_e2e_infer \
  --model /path/to/late34_encoder_ffn.cvimodel \
  --params model-build/reference_params.json \
  --runs 5 --warmup 1 \
  --case frame_000000,/path/to/frame_000000.jpg,0.0:0.0,/path/to/frame_000000/latent.f32,/tmp/out_000000.f32,- \
  --case frame_000227,/path/to/frame_000227.jpg,0.0:0.0,/path/to/frame_000227/latent.f32,/tmp/out_000227.f32,-
```

在 StarryOS 上复现时，将 `scripts/uEnv-e2e.txt` 复制为 `/boot/uEnv.txt` 并创建一次性触发文件 `/boot/ACTONCE.TXT`，重启后 U-Boot 会自动销毁 `ACTONCE.TXT` 并启动 StarryOS 执行 `scripts/run_starry_e2e.sh`，结果落盘至 SD 卡并可复位回 Buildroot 核验。

详细技术方案与实验分析请参阅 [docs/DESIGN_AND_IMPLEMENTATION.md](docs/DESIGN_AND_IMPLEMENTATION.md)。
