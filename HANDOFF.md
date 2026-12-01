# ACT on StarryOS / SG2002 项目交接

更新于 2026-11-30。面向接手此项目的 agent。用户希望继续用 SSH 在荔枝派上验证 ACT，并准备比赛提交材料。

## 当前状态和下一步

**任务一的 TPU 核心已在 StarryOS 实板跑通。当前提交缺口是原始输入到转向判断的完整演示，以及可复现的源代码和设计实现文档。**

1. 以已经在 StarryOS 上跑通的 Stage 4 INT8 版为提交基线。在 StarryOS 的同一入口接入官方左右转样例，从原始 RGB 图像和机器人状态开始，执行图像预处理、状态归一化、TPU 推理、动作反归一化，输出首步左右轮速度和转向。官方示例 `frame_000000` 为左转，`frame_000227` 为右转。按 PyTorch FP32 参考核对输入和方向。
2. 记录提交版在 StarryOS 上的可执行文件大小、模型大小、运行时内存、模型加载耗时、预处理、前向、后处理及端到端耗时。在日志里标出操作系统、模型哈希、样例编号和转向。先把两帧证据跑完整，再按时间复测更多帧并尝试最快候选。
3. 把可移植源码、模型构建配方、依赖、部署命令和板测记录整理到提交仓库。设计文档列清基线版本、性能对照、外部代码来源及授权、自研增量和 AI 使用。保留真实提交历史。赛区托管和报送入口以队伍页面为准。

## 比赛和赛区

- 题目为「面向具身智能的国产操作系统 ACT 模型适配与实时推理优化」。用户贴出的题目页明确属于 **2026 中西部与华南区域赛 · OS 功能挑战**，平台公示窗口到 **12 月 27 日 23:59**。用户此前说自己报的是 **华北区域赛**，其窗口为 **12 月 11 日 23:59**。队伍实际报名场次仍待核对。以希冀平台「我的参赛」中的队伍和选题记录确认后，再确定提交入口及期限。两个区域的公开章程都要求源码、设计实现文档和指定平台托管。PPT、视频等具体要求查已选场次的通知。 [ACT 题目列表](https://os.educg.net/#/sList?TYPE=26OS_ZXHNF) · [中西部与华南场次](https://course.educg.net/sv2/indexexp/contest/contest.jsp?contestCID=0&contestID=gR2x_AABPV0&doVisit=true&my=false) · [华北场次](https://course.educg.net/pages/contest/contest.jsp?contestCID=0&contestID=0lrg4Bx0dd0&my=false&tabDocID=10661851)
- SG2002 上用 C/C++/Rust 跑 ACT TPU 对应任务一的「优秀难度」描述。评审还看完整推理链路、动作方向、工程实现和优化表现。65 ms / 65 MiB 是项目优化目标。官方优先验收正确性，FAQ 未列硬性实时阈值。 [Proj57 参考仓库和验收要求](https://github.com/chenlongos/proj57)

## 工作区和板卡

| 位置 | 用途 |
|---|---|
| [本地工作目录](sg2002-input/) | `D:\ACT\sg2002-input`。含 C/Python 源码、编译和验收脚本、部分模型与板测证据。`D:\ACT` 目前没有 Git 根目录。 |
| 板上 ACT 目录 | `/mnt/data/codex-act-20261117`，位于 SD 卡的 ext4 根分区 `/dev/mmcblk0p2`。优化产物在 `optimization-20261130/`，既有部署包、启动备份、模型和输入也在此 ACT 目录下。 |
| 已恢复的 WSL 工具链 | 发行版 `Ubuntu-Recovered`，资源根目录 `/opt/codex/work/sg2002-act-20261109`。含 `tpu-build/` 的 MLIR、权重和校准表，`tpu-venv/bin/` 的 TPU-MLIR 工具，以及 RISC-V musl 交叉编译器。 |
| Buildroot USB SSH | 首选 `ssh root@10.242.251.1`，USB NCM 备用地址 `10.242.250.1`。板名 `licheervnano-f2fa`。之前校验的 ED25519 主机指纹为 `SHA256:Y3u18Ek8vwVyDqCIJ24dJskYmEeglkV2+DTjGLptdZY`。 |

本地和 SD 卡的 7 项对应文件已核对 SHA-256 一致，包括最快模型、板测可执行文件、启动脚本、StarryOS FIT 和两份验证日志。两边目录各自保留不同材料，重新整理提交时同时参考本地和板上目录。

## 已验证结果

| 环境及模型 | 前向 | ION | 验收 |
|---|---:|---:|---|
| Buildroot，全 BF16 | 86.47 ms | 96.88 MiB | 回归基线 |
| Buildroot，Stage 4 INT8，文件名含 `stage7` | 77.15 ms | 88.77 MiB | 602 帧回归，406 个非死区帧零反转 |
| Buildroot，Stage 3+4 和 Encoder FFN INT8，`late34_encoder_ffn` | **63.84 ms** | **74.14 MiB** | 602 帧回归，406 个非死区帧零反转，1 帧幅值落入死区，首步转向 P99 误差 **0.00188** |
| StarryOS，Stage 4 INT8 | 约 **80 ms** | 尚无可靠读数 | 两帧与相同模型的 Buildroot 输出逐字节一致。每次冷加载约 25.7–25.8 s。 |

- 首步转向定义为反归一化后的 `right_vel - left_vel`。暂定死区 `τ = 0.005`。602 帧是原 666 帧语料排除 64 个分层校准样本后的回归子集，来自同一批板上输入。全套评估脚本同时对比 PyTorch FP32 与板上 BF16。 [量化汇总](sg2002-input/validation/targeted/comparison.json) · [FP32 来源](sg2002-input/validation/provenance.json) · [验收脚本](sg2002-input/evaluate_actions.py)
- 原 BF16 离线张量流水线约 148.05 ms/帧。顺序打包读取加双缓冲预取降至 87.15 ms/帧，666 帧输出逐字节一致。这组数据不含摄像头采集或原始图像预处理。 [逐帧统计](sg2002-input/measurements/prefetch/bf16.csv)
- BF16 的 PMU 显示 Backbone 46.97 ms、Encoder 25.67 ms、Decoder 12.71 ms。Backbone 是主要延迟来源，Encoder 和 Decoder 合计约 71.76 MiB 权重。CV181x 的 W8BF16 探测生成了与 BF16 一致的权重段和指令段。包含 Decoder 的宽范围 FFN INT8 候选出现大量反转。 [PMU 汇总](sg2002-input/profiling/summary.json) · [混合精度构建脚本](sg2002-input/compile_targeted_models.py)
- Buildroot 上已用两帧内存图像实际跑硬件 VPSS，将输出缓冲物理地址经 `CVI_NN_SetTensorPhysicalAddr` 绑定到 TPU。两帧动作输出与拷贝路径逐字节一致，结束后 ION 占用为 0。探针使用独立对齐 BF16 模型。实物摄像头 VI 采集、StarryOS 上的 VPSS 以及最快模型在 StarryOS 的表现均未验收。 [VPSS 日志](sg2002-input/system-validation/vpss-probe.log) · [VPSS 探针](sg2002-input/system-validation/vpss_probe.c)

## 可直接复用的入口和证据

通过 SSH 进入 Buildroot 后，以下脚本各回放 666 帧离线张量。两个脚本应先后运行，避免同时争用同一 TPU 和 ION 池。

```sh
cd /mnt/data/codex-act-20261117/optimization-20261130
sh run_targeted_on_board.sh
sh run_stage7_on_board.sh
```

- 最快候选位于板上 `optimization-20261130/targeted/late34_encoder_ffn.cvimodel`。StarryOS 已验证的 Stage 4 候选位于 `optimization-20261130/accuracy/act_backbone_stage7.cvimodel`。板上 `inputs/` 有两张原始 JPEG 和 `reference_params.json`，`fixtures_all/` 有 666 帧的 `image.f32`、`state.f32`、`latent.f32`。
- 上轮用 Buildroot SSH 启动一次性 StarryOS FIT，StarryOS init 将结果写回 SD 卡。试启动期间 USB 网卡和 SSH 消失，手动复位后回到 Buildroot 并取回日志，日志含 `ACT_STAGE7_TRIAL_PASSED`。一次性标记已消耗，临时 `uEnv.txt` 已清理，`/boot/boot.sd` 与 `/boot/fip.bin` 已和备份逐字节核对。重跑前应安排 UART 日志和板卡物理复位途径。Windows 的 COM3 曾被用户自己的 miniterm 占用，可让用户保留现有串口日志。 [StarryOS 实测日志](sg2002-input/system-validation/starry-stage7.log) · [验收入口源码](sg2002-input/system-validation/run_starry_stage7.sh)
- StarryOS 日志里 `ion_bytes=0` 源于现有 runner 的 Linux ION debugfs 统计路径不可用。提交材料中将该项标作 StarryOS 未测，Buildroot ION 实测另列。约 80 ms 是已验证旧版的 StarryOS TPU 前向，63.84 ms 是较新候选的 Buildroot TPU 前向。
