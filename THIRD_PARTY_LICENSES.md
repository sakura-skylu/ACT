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
   - 从原始 320×240 RGB JPEG 与机器人关节/轮速状态出发，实现零 Python 依赖的完整推理闭环（v1 54.2 KiB / v2 66.3 KiB）；
   - 实现 Pillow 兼容的 Q15 定点可分离抗锯齿双线性缩放、跨帧系数与 LUT 缓存、`count=2/3/4` 行序访存特化及可缓存暂存区连续 `memcpy` 写入，将 Buildroot 纯视觉缩放与归一化压至 **9.2 ms**（总预处理 21.7 ms，较初版浮点加速 ~2.8×），并兼容 `--fuse_preprocess` `uint8` 输入张量；
   - 实现 2-slot `pthread` 双缓冲 CPU/TPU 重叠流水线（`--pipeline`），彻底隐藏预处理耗时，将 Buildroot 原始 320×240 JPEG 端到端稳态吞吐提升至 **55.03 ms（18.17 FPS）**且与串行输出逐字节一致；
   - 实现动作分位数反归一化、首步转向差 `right_vel - left_vel` 计算与死区转向判定，并结合 StarryOS 内核 `/proc/meminfo`、`/proc/meminfo2` 与 `/proc/ion` 实现无 debugfs 下的实时 DMA 占用与零泄漏观测。
2. **PMU 剖析驱动的两轮靶向混合精度量化方案 (`model-build/`)**：
   - 编写 PMU 逐层/描述符归因脚本 (`summarize_pmu.py`)、7 区间有符号转向分层校准选择器 (`prepare_calibration.py`)、靶向混合精度编译框架 (`compile_targeted_models.py`) 与 602 帧 holdout 控制安全门禁脚本 (`evaluate_actions.py`)；
   - 通过两轮共 21 组实板消融精确归因 Decoder 末层 `decoder.layers.3` 为全部 59 次反转的唯一根因，构建出同时突破 `<65 ms` 与 `<65 MiB` 且 406/406 非死区帧零反转的帕累托前沿模型（`late34_enc_all_dec0_ffn_dec012_attn`：60.27 ms / 62.22 MiB / P99 0.00290；`late234_enc_all_dec01_ffn`：53.92 ms / 63.31 MiB；`late234_enc_all_dec012_ffn`：53.36 ms / 60.17 MiB）。
3. **高吞吐流水线与硬件零拷贝验证 (`src/act_packed_bench.c`, `src/vpss_probe.c`)**：
   - 实现连续打包读取 + 双缓冲多线程预取，将 666 帧离线回放流水线从 148.05 ms/帧压至 87.15 ms/帧（BF16）；
   - 在 Buildroot 实板跑通硬件 VPSS 缩放并通过 `CVI_NN_SetTensorPhysicalAddr` 绑定物理地址零拷贝输入 TPU，两帧输出与拷贝路径逐字节一致。
4. **StarryOS 实板部署、内核瓶颈根因定位与补丁集 (`scripts/`, `patches/`)**：
   - 设计安全的一次性 U-Boot FIT 引导方案（`ACTONCE.TXT` 自动销毁回退 Buildroot），实现无人值守 SD 卡日志落盘与逐字节回归核对；
   - 定位 StarryOS `/dev/ion` 共享全局页分配器与 VFS `PageCache` 导致的连续 DMA 分配 `ENOMEM`，以及 `sg2002-tpu` 缺少平头哥 C906 dcache 刷/失效指令导致 `/dev/ion` 被迫非缓存映射（并遗漏 VMA retainer）的深层内核根因，并交付两份经 `git apply --check` 针对 `tgoskits` (`93ad9be`) 校验的内核补丁。

## 3. AI 辅助工具使用声明

本项目在开发与文档整理过程中使用了大语言模型编码代理（Codex / Antigravity）辅助完成：
- C 推理框架、Python 量化消融/评测脚本及 Shell 验证脚本的编写与重构；
- StarryOS 内核源码（`sg2002-tpu/src/ion/heap.rs`、`StarryOS/kernel/src/pseudofs/proc.rs`）中 ION 分配与 `/proc/meminfo` 机制的定位分析；
- 实验数据整理与设计实现文档撰写。

所有关键编译产物、模型权重哈希、602 帧控制回归指标以及 Buildroot / StarryOS 实板端到端日志均由本队在真实 LicheeRV Nano (SG2002) 硬件上实测生成并逐字节核验，不含有任何模拟或虚构数据。
