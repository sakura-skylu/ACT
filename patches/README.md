# StarryOS 10.0.0 (`tgoskits`) 内核侧优化补丁集（三联补丁全部实板编译与验收）

本目录包含针对 **StarryOS 10.0.0 (`rcore-os/tgoskits`, commit `93ad9be`)** 在 Sipeed LicheeRV Nano (Sophgo SG2002 / T-Head C906) 上部署 ACT 推理时定位到的三项内核级性能与可观测性补丁。三份补丁均已按顺序通过干净上游 `93ad9be` 的 `git apply --check`、`cargo test -p sg2002-tpu` 与 `-D warnings` 零警告全量编译，并打包为独立实验内核 `starry-act-patched.fit` 在 **SG2002 实板**完成两阶段（补丁 0001+0002 与补丁 0001+0002+0003）全量 4 模型 ×（串行 + 20 帧流水线）比特级一致验收（日志见 [../evidence/starry-e2e-patched.log](../evidence/starry-e2e-patched.log) 与 [../evidence/starry-e2e-v3.log](../evidence/starry-e2e-v3.log)）。

## 补丁清单

### 1. `0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch`（7 文件，+101 / -18 行）
- **根因定位**：
  1. `os/StarryOS/kernel/src/pseudofs/dev/ion/device.rs` 在 `ION_IOC_ALLOC` 时丢弃了 `libcviruntime.so` 显式传入的 `alloc_data.flags = ION_FLAG_CACHED (1)`；
  2. `file/ion.rs`、`pseudofs/dev/ion/device.rs` 与 `syscall/mm/mmap.rs`（`IonBufferFile` 快速路径）无条件强制 `MappingFlags::UNCACHED`，导致用户态拷贝 602 KB FP32 输入张量仅 ~85 MB/s（`copy_in_ms = 6.6–7.1 ms`，比 Linux 慢 **11×**）；
  3. `pseudofs/dev/tpu/device.rs` 的 4 个缓存 ioctl 仅调用 `fence iorw, iorw` 空桩，未调用 `ax_hal::mem::dcache_range`（平头哥 C906 `th.dcache.cpa` / `th.dcache.cipa` + `th.sync.is`）；
  4. 原 `DeviceMmap` 未绑定 `Some(Arc<IonBuffer>)` VMA 生命周期锚点，存在先 `close(fd)` 后访问映射区域的提前释放风险。
- **修复内容**：保留 `ION_FLAG_CACHED`、按需映射 `PhysicalCached` 并挂载 `Some(Arc<IonBuffer>)` 锚点，在 `tpu/device.rs` 中经 `phys_ram_ranges()` 校验后调用 `ax_hal::mem::dcache_range`（并在 `submit_dmabuf` 前对 cached dmabuf 执行 `Clean`）。

### 2. `0002-starryos-proc-ion-observability.patch`（2 文件，+15 / -0 行）
- **根因定位**：StarryOS 尚未实现 Linux `/sys/kernel/debug/ion/cvi_carveout_heap_dump/summary`，用户态难以按字节直接观测 ION 实时占用与归零。
- **修复内容**：为 `IonBufferManager` 新增 `stats() -> (usize, usize)`，在 `#[cfg(feature = "sg2002")]` 下注册 `/proc/ion` 输出 `buffers:<n> used:<bytes>`。

### 3. `0003-sg2002-tpu-adaptive-irq-wait-and-proc-tpu.patch`（4 文件，+47 / -15 行）
- **根因定位**：`drivers/tpu/sg2002-tpu/src/tpu/device.rs` 将 `WAIT_POLL_INTERVAL_US` 固定为 **`100 µs`（10 kHz）**——即使 SG2002 硬件 TDMA 外部中断已经正常工作，TPU worker 在一次 56 ms 推理中仍会被定时器唤醒、上下文切换并读 MMIO **~560 次**！在单核 C906 上这既为纯 TPU 前向引入了 **~2.5–2.8 ms** 额外开销，又严重打断 `--pipeline` 后台预处理线程（导致 `mean_wait_pre_ms = 40.3 ms`，吞吐卡在 10.13 FPS）。
- **修复内容**：
  - 将 `run_one` 内的 `wait_irq` 升级为**自适应事件驱动阻塞等待**：当确认外部 IRQ 活跃（`irq_handler_hits > 0`）且注入了阻塞等待函数时，使用 `WAIT_IRQ_INTERVAL_US = 250_000`（250 ms 长窗口纯中断唤醒，彻底消除 10 kHz 定时打断）；尚未观测到外部 IRQ 时保留 `WAIT_POLL_FALLBACK_US = 100` 短窗口 MMIO 轮询兜底；
  - 暴露 `global_tpu_irq_stats()` 并在 `#[cfg(feature = "sg2002")]` 下注册 `/proc/tpu`（输出 `irq_hits:<n> poll_hits:<m>`），实板测得 **`irq_hits:180 poll_hits:0`**。

## SG2002 实板三阶段演进对照（原版 → 补丁 0001+0002 → 补丁 0001+0002+0003）

原始日志：[../evidence/starry-e2e-v2.log](../evidence/starry-e2e-v2.log) → [../evidence/starry-e2e-patched.log](../evidence/starry-e2e-patched.log) → [../evidence/starry-e2e-v3.log](../evidence/starry-e2e-v3.log) vs [../evidence/buildroot-e2e-v2.log](../evidence/buildroot-e2e-v2.log)：

| 模型 | 指标 | StarryOS 原版 (`93ad9be`) | + 补丁 0001+0002 (ION Cached) | **+ 补丁 0003 (自适应 IRQ 等待)** | Buildroot 5.10.4 | 相对原版总提升 |
|---|---|---:|---:|---:|---:|---|
| `late34_encoder_ffn` | `copy_in_ms` / TPU 前向 | 6.64 ms / 66.85 ms | 0.627 ms / 66.96 ms | **0.628 ms / 64.20 ms (`<65`!)** | 0.62 ms / 63.55 ms | copy **10.6×**，前向 **-2.65 ms**（差 Linux 0.65 ms） |
| `late34_encoder_ffn` | `--pipeline` 20 帧 | 7.23 FPS (138.2 ms) | 9.17 FPS (109.0 ms) | **11.75 FPS (85.1 ms, p50 68.9 ms)** | 15.27 FPS (65.5 ms) | 吞吐 **+62.5%** |
| `late34_enc_all_dec0_ffn_dec012_attn` | `copy_in_ms` / TPU 前向 | 6.56 ms / 63.13 ms | 0.627 ms / 63.21 ms | **0.629 ms / 60.63 ms** | 0.62 ms / 59.94 ms | copy **10.4×**，前向 **-2.50 ms**（差 Linux 0.69 ms） |
| `late34_enc_all_dec0_ffn_dec012_attn` | `--pipeline` 20 帧 | 8.82 FPS (113.3 ms) | 9.58 FPS (104.4 ms) | **14.93 FPS (67.0 ms, wait 3.2 ms)** | 16.16 FPS (61.9 ms) | 吞吐 **+69.3%**（达 Linux **92.4%**） |
| `late234_enc_all_dec01_ffn` | `copy_in_ms` / TPU 前向 | 6.64 ms / 56.81 ms | 0.623 ms / 56.84 ms | **0.624 ms / 54.19 ms** | 0.62 ms / 53.56 ms | copy **10.6×**，前向 **-2.62 ms**（差 Linux 0.63 ms） |
| `late234_enc_all_dec01_ffn` | `--pipeline` 20 帧 | 8.94 FPS (111.8 ms) | 9.86 FPS (101.4 ms) | **15.49 FPS (64.6 ms, wait 6.0 ms)** | 17.98 FPS (55.6 ms) | 吞吐 **+73.3%** |
| `late234_enc_all_dec012_ffn` | `copy_in_ms` / TPU 前向 | 7.10 ms / 56.12 ms | 0.624 ms / 56.13 ms | **0.625 ms / 53.66 ms** | 0.62 ms / 53.00 ms | copy **11.4×**，前向 **-2.46 ms**（差 Linux 0.66 ms） |
| `late234_enc_all_dec012_ffn` | `--pipeline` 20 帧 | 9.31 FPS (107.4 ms) | 10.13 FPS (98.7 ms) | **16.24 FPS (61.6 ms, p50 57.8 ms)** | 18.17 FPS (55.0 ms) | 吞吐 **+74.4%**（达 Linux **89.4%**） |
| 全部 4 模型（8 组测试） | 一致性 / `/proc/ion` / `/proc/tpu` | `ion_bytes=unavailable` | 8/8 一致，`/proc/ion` 归零 | **8/8 逐字节一致，`ion_after=0`，`irq_hits:180 poll_hits:0`** | 基准 | **零精度损失、零泄漏、100% 硬件中断** |

## 应用与编译方式

```sh
cd /path/to/tgoskits
git checkout 93ad9be
git apply /path/to/patches/0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch
git apply /path/to/patches/0002-starryos-proc-ion-observability.patch
git apply /path/to/patches/0003-sg2002-tpu-adaptive-irq-wait-and-proc-tpu.patch

cargo test -p sg2002-tpu
cargo xtask starry quick-start licheerv-nano-sg2002 build
```
