# StarryOS 10.0.0 (`tgoskits`) 内核侧优化补丁集（已实板编译与验收）

本目录包含针对 **StarryOS 10.0.0 (`rcore-os/tgoskits`, commit `93ad9be`)** 在 Sipeed LicheeRV Nano (Sophgo SG2002 / T-Head C906) 上部署 ACT 推理时定位到的两项内核级性能与可观测性补丁。两份补丁**文件集互不重叠**，均已通过 `git apply --check`、`cargo test -p sg2002-tpu`、`cargo build -p starryos --release -D warnings` 零警告全量编译，并打包为独立实验内核 `starry-act-patched.fit`（SHA-256 `ffd59e06...`）在 **SG2002 实板**完成 4 模型 ×（串行 + 20 帧流水线）全量比特级一致验收（原始日志见 [../evidence/starry-e2e-patched.log](../evidence/starry-e2e-patched.log)）。

## 补丁清单

### 1. `0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch`（7 文件，+101 / -18 行）
- **根因定位**：
  1. `os/StarryOS/kernel/src/pseudofs/dev/ion/device.rs` 在 `ION_IOC_ALLOC` 时丢弃了用户态（`libcviruntime.so`）显式传入的 `alloc_data.flags = ION_FLAG_CACHED (1)`；
  2. `os/StarryOS/kernel/src/file/ion.rs`、`pseudofs/dev/ion/device.rs` 与 **`os/StarryOS/kernel/src/syscall/mm/mmap.rs`（`IonBufferFile` 专用快速路径）** 无条件将全部 `/dev/ion` 映射标记为 `MappingFlags::UNCACHED`（不带 C906 PTE `C` 缓存位），导致用户态写入 602 KB FP32 输入张量仅 ~85 MB/s（`copy_in_ms = 6.6–7.1 ms`，比 Buildroot Linux `0.62 ms` 慢 **11×**）；
  3. `os/StarryOS/kernel/src/pseudofs/dev/tpu/device.rs` 的 `cache_flush` / `cache_invalidate` / `dmabuf_flush_fd` / `dmabuf_invld_fd` 仅调用 `sg2002-tpu` 内的 `fence iorw, iorw` 空桩，未调用 StarryOS 平台 HAL 已实现的平头哥 C906 数据缓存维护接口 `ax_hal::mem::dcache_range`（底层对应 `th.dcache.cpa` / `th.dcache.cipa` + `th.sync.is`）；
  4. 原 `/dev/ion` 与 `IonBufferFile` 的 `DeviceMmap` 未传入 `Some(Arc<IonBuffer>)` VMA 生命周期锚点，存在用户态先 `close(fd)` 后继续访问映射区域导致底层 DMA 页提前释放的 UAF 风险。
- **修复内容**：
  - `drivers/tpu/sg2002-tpu/src/ion/{types.rs,mod.rs,heap.rs}`：新增 `ION_FLAG_CACHED = 1`、`IonBuffer::new_with_flags` / `is_cached()` 及 `IonHeapManager::alloc_buffer_with_flags`（保持原 `alloc_buffer` 向后兼容）；
  - `os/StarryOS/kernel/src/file/ion.rs` & `pseudofs/dev/ion/device.rs` & `syscall/mm/mmap.rs`：传递 `alloc_data.flags`，按 `buffer.is_cached()` 选择 `DeviceMmap::PhysicalCached`（省略 `MappingFlags::UNCACHED`）或 `DeviceMmap::Physical`，并在 `DeviceMmap` 中挂载 `Some(Arc<IonBuffer>)` 锚定 VMA 生命周期；
  - `os/StarryOS/kernel/src/pseudofs/dev/tpu/device.rs`：新增 `maintain_dma_cache`（先校验 `[paddr, paddr + size)` 完整落入 `phys_ram_ranges()` 防止非法物理地址触发异常，再经 `phys_to_virt` 调用 `ax_hal::mem::dcache_range`），接入全部 4 个缓存 ioctl 并在 `submit_dmabuf` 提交前对 cached dmabuf 执行 `DCacheOp::Clean`。

### 2. `0002-starryos-proc-ion-observability.patch`（2 文件，+15 / -0 行）
- **根因定位**：StarryOS 尚未实现 Linux `/sys/kernel/debug/ion/cvi_carveout_heap_dump/summary`，用户态难以按字节直接观测 ION 缓冲区数量与总占用。
- **修复内容**：
  - `drivers/tpu/sg2002-tpu/src/ion/buffer.rs`：新增 `IonBufferManager::stats() -> (usize, usize)`；
  - `os/StarryOS/kernel/src/pseudofs/proc.rs`：在 `#[cfg(feature = "sg2002")]` 下注册 `/proc/ion`，输出 `buffers:<n> used:<bytes>`，与 `src/act_e2e_infer.c` 的自动回退读取无缝衔接。

## SG2002 实板补丁前后对比（同一 `act_e2e_infer_v2` 二进制）

完整日志对照：[../evidence/starry-e2e-v2.log](../evidence/starry-e2e-v2.log)（未打补丁） vs [../evidence/starry-e2e-patched.log](../evidence/starry-e2e-patched.log)（应用本补丁集重编 `starry-act-patched.fit`）：

| 模型 | 指标 | StarryOS 原版 (`93ad9be`) | **StarryOS 补丁版** | Buildroot 5.10.4 | 实板提升 |
|---|---|---:|---:|---:|---|
| `late34_encoder_ffn` | 串行 `copy_in_ms` | 6.64–7.13 ms | **0.627 ms** | 0.62 ms | **10.6–11.4× 加速**（追平 Linux） |
| `late34_encoder_ffn` | 流水线 `mean_copy_ms` / FPS | 18.36 ms / 7.23 FPS | **1.56 ms / 9.17 FPS** | 0.64 ms / 15.27 FPS | copy **11.8×**，吞吐 **+26.8%** |
| `late34_enc_all_dec0_ffn_dec012_attn` | 串行 `copy_in_ms` | 6.56–7.10 ms | **0.627–0.779 ms** | 0.62 ms | **8.4–11.3× 加速** |
| `late34_enc_all_dec0_ffn_dec012_attn` | 流水线 `mean_copy_ms` / FPS | 16.13 ms / 8.82 FPS | **1.45 ms / 9.58 FPS** | 0.63 ms / 16.16 FPS | copy **11.2×**，吞吐 **+8.6%** |
| `late234_enc_all_dec01_ffn` | 串行 `copy_in_ms` | 6.64–7.12 ms | **0.623 ms** | 0.62 ms | **10.7–11.4× 加速** |
| `late234_enc_all_dec01_ffn` | 流水线 `mean_copy_ms` / FPS | 16.84 ms / 8.94 FPS | **1.12 ms / 9.86 FPS** | 0.63 ms / 17.98 FPS | copy **15.0×**，吞吐 **+10.3%** |
| `late234_enc_all_dec012_ffn` | 串行 `copy_in_ms` | 7.10–7.12 ms | **0.624–0.625 ms** | 0.62 ms | **11.4× 加速**（追平 Linux） |
| `late234_enc_all_dec012_ffn` | 流水线 `mean_copy_ms` / FPS | 16.27 ms / 9.31 FPS | **1.36 ms / 10.13 FPS** | 0.63 ms / 18.17 FPS | copy **11.9×**，突破 **10 FPS (<100 ms/帧)** |
| 全部 4 模型（8 组测试） | DMA 缓存一致性 & `/proc/ion` | `ion_bytes=unavailable` | **8/8 逐字节一致 (`cmp` 0)，`/proc/ion` 精确匹配且退出归零 (`0 B`)** | 基准 | **零精度损失、零内存泄漏** |

## 应用与编译方式

```sh
cd /path/to/tgoskits
git checkout 93ad9be
git apply /path/to/patches/0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch
git apply /path/to/patches/0002-starryos-proc-ion-observability.patch

# 单元测试与 SG2002 零警告内核编译
cargo test -p sg2002-tpu
RUSTFLAGS="-D warnings" cargo xtask starry quick-start licheerv-nano-sg2002 build
```
