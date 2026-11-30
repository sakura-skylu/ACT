# 面向国产操作系统 StarryOS 的 ACT 模型 SG2002 TPU 适配与实时推理优化

2026 全国大学生计算机系统能力大赛 · 操作系统设计赛（中西部与华南区域赛 · OS 功能挑战 · 任务一「优秀难度」）。

本项目面向 **Sipeed LicheeRV Nano (Sophgo SG2002 / CV181x, RISC-V C906 + 1 TOPS TPU, 256 MiB DDR)** 硬件平台，在国产 Rust 宏内核操作系统 **StarryOS 10.0.0** 上实现了具身智能 **ACT (Action Chunking with Transformers)** 策略模型的纯 C 零 Python 依赖端到端 TPU 推理闭环，并结合 TPU PMU 逐层剖析、靶向混合精度量化、Q15 定点视觉预处理、双缓冲预取流水线、硬件 VPSS 零拷贝探索及 StarryOS 页缓存/DMA 内存调度排查，完成了全链路性能优化与实板验收。

---

## 核心实板成果一览

### 1. StarryOS 10.0.0 与 Buildroot Linux 端到端实板对比（原始 320×240 JPEG + 原始状态 `[0.0, 0.0]` → 转向决策）

同一 `act_e2e_infer`（strip 后 **55,520 B / 54.2 KiB**）在两个操作系统上均以**逐字节一致**的输出通过官方左右转样例验证（详见 [evidence/starry-e2e.log](evidence/starry-e2e.log) 与 [evidence/buildroot-e2e-smoke.log](evidence/buildroot-e2e-smoke.log)）：

| 操作系统与模型 | 模型大小 | 冷加载耗时 | 预处理 | TPU 前向 (均值 / P95) | 后处理 | 端到端耗时 | 内存占用 (ION / StarryOS `MemAvailable` Δ) | 进程峰值 RSS | `frame_000000` / `frame_000227` 转向 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Buildroot · 全 BF16（基线） | 95.30 MiB | ~8.5 s | — | 86.47 ms | — | — | 96.88 MiB ION | — | 回归基线 |
| Buildroot · Stage 4 INT8 (`act_backbone_stage7`) | 87.20 MiB | 8.17 s | 25.2–42.6 ms | 76.90 / 76.94 ms | 0.004 ms | 102.1–119.5 ms | 88.77 MiB ION（退出归零） | 3,576 KiB | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |
| Buildroot · 最快混合精度 (`late34_encoder_ffn`) | **72.56 MiB** | 6.79 s | **25.1–26.2 ms** | **63.55 / 63.57 ms** | 0.004 ms | **88.7–89.8 ms (~11.2 FPS)** | **74.14 MiB ION**（退出归零） | 3,608 KiB | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |
| **StarryOS 10.0.0 · Stage 4 INT8 (`act_backbone_stage7`)** | 87.20 MiB | 26.19 s | 78.9–119.9 ms | 80.06 / 80.21 ms | 0.018 ms | 159.0–200.0 ms | **97.07 MiB** (`MemAvail` Δ; 释放残留 123 KiB) | **2,788 KiB** | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |
| **StarryOS 10.0.0 · 最快混合精度 (`late34_encoder_ffn`)** | **72.56 MiB** | **21.30 s** | **61.2–79.2 ms** | **66.84 / 67.03 ms** | 0.018 ms | **128.1–146.1 ms (~7.8 FPS)** | **82.12 MiB** (`MemAvail` Δ; 释放残留 90 KiB) | **3,092 KiB** | **LEFT** (`+0.008691`) / **RIGHT** (`-0.005762`) |

> **注**：StarryOS 暂未实现 Linux ION debugfs（`/sys/kernel/debug/ion/...`），日志如实输出 `ion_bytes=unavailable`，并通过读取 StarryOS 内核 `proc.rs` 实现的 `/proc/meminfo` 中 `MemAvailable` 加载前后差值精确观测 DMA+运行时总占用及释放归还情况；Buildroot 侧另以 Linux ION debugfs 实测记录。

### 2. 精度与控制安全性（602 帧 Holdout 回归 + 官方左右转样例）

- **官方双帧端到端核对 PyTorch FP32**（死区阈值 $\tau = 0.005$，转向差定义 `turn_delta = right_vel - left_vel`）：
  - `frame_000000.jpg`（左转）：PyTorch FP32 `+0.009020 (LEFT)` vs StarryOS 端到端 `+0.008691 (LEFT)`（误差 `0.000329`）。
  - `frame_000227.jpg`（右转）：PyTorch FP32 `-0.005805 (RIGHT)` vs StarryOS 端到端 `-0.005762 (RIGHT)`（误差 `0.000043`）。
- **602 帧 Holdout 控制门禁**（666 帧全语料剔除 64 帧分层校准集，详见 [evidence/targeted-comparison.json](evidence/targeted-comparison.json)）：
  - `late34_encoder_ffn`：406 个非死区参考帧 **0 次转向反转**，首步转向 P99 误差 **0.00188**，8 步 Chunk RMSE **0.000784**；相比宽范围/Decoder FFN INT8（59 次转向反转）彻底消除了控制反转风险。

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
├── scripts/
│   ├── run_starry_e2e.sh              # StarryOS / Buildroot 统一端到端验收入口
│   ├── uEnv-e2e.txt                   # U-Boot 一次性 StarryOS FIT 引导配置
│   ├── run_targeted_on_board.sh       # 666 帧靶向混合精度板上回归脚本
│   ├── run_stage7_on_board.sh         # 666 帧 Stage 4 板上回归脚本
│   └── pack_fixtures.sh               # 连续打包张量语料生成脚本
└── evidence/
    ├── starry-e2e.log                 # StarryOS 10.0.0 双模型端到端实板完整日志
    ├── buildroot-e2e-smoke.log        # Buildroot Linux 同入口端到端烟测日志
    ├── starry-stage7.log              # 早期 StarryOS 静态基线实测日志
    ├── vpss-probe.log                 # Buildroot VPSS 硬件零拷贝实测日志
    ├── pmu-summary.json               # BF16 TPU PMU 剖析汇总
    ├── targeted-comparison.json       # 8 组混合精度 602 帧 Holdout 对比汇总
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
