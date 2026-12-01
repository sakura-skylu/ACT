# StarryOS 10.0.0 (`tgoskits`) 内核侧优化补丁集

本目录包含针对 **StarryOS 10.0.0 (`rcore-os/tgoskits`, commit `93ad9be`)** 在 Sipeed LicheeRV Nano (Sophgo SG2002 / T-Head C906) 上部署 ACT 推理时定位到的内核级性能与可观测性瓶颈补丁，均已通过 `git apply --check` 针对上游 `tgoskits` 源码树校验。

## 补丁清单

### 1. `0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch`
- **根因定位**：
  1. `drivers/tpu/sg2002-tpu/src/tpu/device.rs` 中的 `cache_flush_paddr` 与 `cache_invalidate_paddr` 仅执行了 `fence iorw, iorw`，未发出平头哥 C906 物理地址数据缓存维护指令（`th.dcache.cpa` / `th.dcache.cipa` + `th.sync.is`，而 `components/axcpu/src/arch/riscv64/cache.rs` 已实现了相同的指令序列）。
  2. 因此 `os/StarryOS/kernel/src/file/ion.rs` 与 `os/StarryOS/kernel/src/pseudofs/dev/ion/device.rs` 被迫以非缓存模式 `DeviceMmap::Physical(..., None)` 映射全部 `/dev/ion` 缓冲区，导致用户态写入 76 MB 模型权重、写入 150,528 个 FP32 输入像素及读取动作输出全部退化为非缓存总线事务（造成 StarryOS 预处理与后处理显著慢于 Buildroot Linux 2.5–4.5×）。
  3. 同时原 `mmap` 未向 `DeviceMmap` 传入 `Some(Arc<IonBuffer>)` VMA 生命周期锚点，若用户态先 `close(ion_fd)` 再使用映射区域存在提前释放风险。
- **修复内容**：
  - 在 `Sg2002Tpu::cache_flush_paddr` / `cache_invalidate_paddr` 中接入 C906 64 字节行粒度物理地址刷/失效指令（`.long 0x0295000b` / `.long 0x02b5000b` + `.long 0x01b0000b` + `fence iorw, iorw`），响应 `libcviruntime.so` 已有的 `CVITPU_DMABUF_FLUSH*` / `CVITPU_DMABUF_INVLD*` ioctl；
  - 将 `/dev/ion` 映射升级为 `DeviceMmap::PhysicalCached(..., Some(retainer))`，兼顾缓存加速与 VMA 引用安全。

### 2. `0002-starryos-proc-ion-observability.patch`
- **根因定位**：StarryOS 尚未实现 Linux `/sys/kernel/debug/ion/cvi_carveout_heap_dump/summary`，用户态难以直接观测 ION 实时占用与释放归零状态。
- **修复内容**：
  - 为 `sg2002_tpu::ion::IonBufferManager` 新增 `stats() -> (usize, usize)`；
  - 在 `os/StarryOS/kernel/src/pseudofs/proc.rs`（`#[cfg(feature = "sg2002")]` 下）注册 `/proc/ion`，输出与 Linux debugfs 兼容的 `buffers:<n> used:<bytes>`，`src/act_e2e_infer.c` 已内置自动回退读取 `/proc/ion` 及 StarryOS 原生 `/proc/meminfo2`。

## 应用方式

```sh
cd /path/to/tgoskits
git checkout 93ad9be
git apply /path/to/patches/0001-sg2002-tpu-thead-dcache-and-cached-ion-mmap.patch
git apply /path/to/patches/0002-starryos-proc-ion-observability.patch
```

> **说明**：本补丁集已在 `tgoskits` (`93ad9be`) 上完成静态源码核对与 `git apply --check` 验证；当前实板验证日志仍基于未打补丁的 StarryOS 10.0.0 官方镜像（避免在无人值守期间重刷内核 FIT），打补丁重编 `starry-act.fit` 后可通过 `scripts/uEnv-e2e.txt` 安全一次性实板验收。
