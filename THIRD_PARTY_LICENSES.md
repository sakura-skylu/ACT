# 外部代码、模型来源授权与 AI 使用声明

本项目遵循 2026 全国大学生计算机系统能力大赛操作系统设计赛（中西部与华南区域赛 · OS 功能挑战）关于开源溯源、自研增量与 AI 辅助声明的要求，所有外部依赖与工具按实记录如下。

## 1. 外部代码与模型来源

| 组件 | 来源 / 固定版本 | 开源协议 | 用途 |
|---|---|---|---|
| **Proj57 ACT 参考代码** | `https://github.com/chenlongos/proj57` (commit `6705a2624f33a2ef69663bc3b84cd50b7f1be8d2`) | 参见上游仓库声明 | 官方赛题模型结构定义、归一化参数 (`reference_params.json`) 与 PyTorch FP32 验收基线 |
| **Proj57 ACT 预训练权重** | `https://huggingface.co/bobodai/proj57_model` (rev `294847a4c873ae739f11292bcc7847535418ec11`, SHA-256 `e3fd21a3...`) | 参见上游仓库声明 | 导出 ONNX/MLIR 与生成 666 帧 PyTorch FP32 黄金参考 |
| **StarryOS / tgoskits** | `https://github.com/rcore-os/tgoskits` (StarryOS 10.0.0 for SG2002 / LicheeRV Nano) | Apache-2.0 / MIT / GPL-3.0（按上游子模块） | 目标国产 Rust 宏内核操作系统与 `/dev/cvi-tpu0`、`/dev/ion` 驱动 |
| **Sophgo TPU-MLIR & CVI Runtime** | Sophgo `tpu-mlir` v1.30.2-20260831 & `cviruntime` 1.4.0 (`cviruntime.h`, `libcviruntime.so` 等) | Apache-2.0 | SG2002 (CV181x) 模型量化编译与 TPU 推理运行时接口 |
| **stb_image.h** | `https://github.com/nothings/stb` (`src/third_party/stb_image.h`) | Public Domain (Unlicense) / MIT 双许可 | 纯 C 端到端推理程序中的零依赖 JPEG 解码 |
| **Xuantie RISC-V musl 工具链** | `riscv64-unknown-linux-musl-gcc` | GPL-3.0 with GCC Runtime Exception / MIT (musl) | 面向 SG2002 C906 的 RISC-V 64 位交叉编译 |

## 2. 本队自研增量内容

1. **StarryOS / Buildroot 双平台端到端纯 C ACT 推理引擎 (`src/act_e2e_infer.c`)**：
   - 从原始 320×240 RGB JPEG 与机器人关节/轮速状态出发，实现零 Python 依赖的完整推理闭环；
   - 实现 Pillow 兼容的 Q15 定点可分离抗锯齿双线性缩放与 256 项 ImageNet 归一化查表（LUT），将单核 C906 CPU 预处理从 61.8 ms 降至 25.1 ms（Buildroot）；
   - 实现动作分位数反归一化、首步转向差 `right_vel - left_vel` 计算与死区转向判定（`LEFT` / `RIGHT` / `STRAIGHT`）；
   - 结合 StarryOS 内核 `/proc/meminfo` 实现机制，新增模型加载前/后/清理后的 `MemAvailable` 差值与残留观测，填补 StarryOS 无 Linux ION debugfs 下的实时内存与无泄漏验收能力。
2. **PMU 剖析驱动的靶向混合精度量化方案 (`model-build/`)**：
   - 编写 PMU 逐层/描述符归因脚本 (`summarize_pmu.py`)、7 区间有符号转向分层校准选择器 (`prepare_calibration.py`)、靶向混合精度编译框架 (`compile_targeted_models.py`) 与 602 帧 holdout 控制安全门禁脚本 (`evaluate_actions.py`)；
   - 通过 8 组消融实验定位 Decoder FFN 敏感性根因，得出 `late34_encoder_ffn`（Backbone Stage 3+4 + Encoder FFN INT8，保护 Decoder BF16）方案，在 406 个非死区帧实现 0 转向反转的同时实现大幅提速与显存压缩。
3. **高吞吐流水线与硬件零拷贝验证 (`src/act_packed_bench.c`, `src/vpss_probe.c`)**：
   - 实现连续打包读取 + 双缓冲多线程预取，将 666 帧离线回放流水线从 148.05 ms/帧压至 87.15 ms/帧（BF16）；
   - 在 Buildroot 实板跑通硬件 VPSS 缩放并通过 `CVI_NN_SetTensorPhysicalAddr` 绑定物理地址零拷贝输入 TPU，两帧输出与拷贝路径逐字节一致。
4. **StarryOS 实板部署、PageCache/DMA 冲突定位与自动化验证体系 (`scripts/run_starry_e2e.sh`, `scripts/uEnv-e2e.txt`)**：
   - 设计安全的一次性 U-Boot FIT 引导方案（`ACTONCE.TXT` 自动销毁回退 Buildroot），实现无人值守 SD 卡日志落盘与逐字节回归核对；
   - 定位 StarryOS `/dev/ion` 共享全局页分配器与 VFS `PageCache` 导致的 90 MB 连续 DMA 分配 `ENOMEM` 根因，并通过加载前零冗余读盘顺序修复，使 `stage7` 与 `late34_encoder_ffn` 双模型均在 StarryOS 10.0.0 实板一次性通过端到端验收。

## 3. AI 辅助工具使用声明

本项目在开发与文档整理过程中使用了大语言模型编码代理（Codex / Antigravity）辅助完成：
- C 推理框架、Python 量化消融/评测脚本及 Shell 验证脚本的编写与重构；
- StarryOS 内核源码（`sg2002-tpu/src/ion/heap.rs`、`StarryOS/kernel/src/pseudofs/proc.rs`）中 ION 分配与 `/proc/meminfo` 机制的定位分析；
- 实验数据整理与设计实现文档撰写。

所有关键编译产物、模型权重哈希、602 帧控制回归指标以及 Buildroot / StarryOS 实板端到端日志均由本队在真实 LicheeRV Nano (SG2002) 硬件上实测生成并逐字节核验，不含有任何模拟或虚构数据。
