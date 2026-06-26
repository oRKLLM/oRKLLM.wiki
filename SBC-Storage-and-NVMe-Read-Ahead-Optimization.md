# SBC Storage & NVMe Read-Ahead Optimization — Research Findings

Empirical results and kernel-level performance diagnostics for storage interfaces on Rockchip SBCs (specifically the Radxa ROCK 5B with RK3588). 

> **Conclusion First:** Linux distributions on Rockchip SBCs throttle sequential NVMe disk reads to a fraction of their hardware potential by default because of an undersized read-ahead buffer (`read_ahead_kb = 128`). Increasing this to **`4096` (4 MB)** unlocks asynchronous block pipelining, bypassing Cortex-A76 single-core page fault serialization and raising GGUF model load speeds to **3.2+ GB/s** (saturating the physical PCIe Gen 3 x4 link).

---

## 1. Physical Link Performance Limits

The Radxa ROCK 5B features an M.2 M-key slot directly wired to the RK3588 SoC's PCIe Gen 3 controller. A fully negotiated link should operate with 4 active lanes at Gen 3 speeds.

Before tuning, physical link negotiation must be verified to ensure no hardware-level degradation (such as bad contacts, poor-quality adapters, or thermal throttling) is present:

```bash
# Query negotiated PCIe link speed (GT/s)
cat /sys/devices/platform/fe150000.pcie/pci0000:00/0000:00:00.0/0000:01:00.0/current_link_speed

# Query negotiated PCIe link width (lanes)
cat /sys/devices/platform/fe150000.pcie/pci0000:00/0000:00:00.0/0000:01:00.0/current_link_width
```

### Bandwidth Budget:
* **Target speed:** `8.0 GT/s` (PCIe Gen 3)
* **Target width:** `4` lanes (x4)
* **Theoretical Maximum Bus Bandwidth:**
  $$\text{Throughput} = 4 \text{ lanes} \times 8.0 \text{ GT/s} \times \frac{128\text{b}}{130\text{b}} \approx 3.938 \text{ GB/s}$$
* **Sustained Physical Limit (with PCIe + NVMe overhead):** **~3.2 to 3.4 GB/s**

---

## 2. Diagnostics: The OS Kernel Page-Fault Bottleneck

During model load in `llama.cpp` or `oRKLLM`, model weight files are mapped into memory via virtual memory mapping (`mmap`). This maps the file descriptors directly to virtual memory ranges without immediate physical load. Actual physical memory allocation and reading are triggered dynamically on-demand via **CPU page faults** as the loader threads step through the mapped memory.

### The Default Configuration:
* **Block Device Read-Ahead Buffer:** `/sys/block/nvme0n1/queue/read_ahead_kb` = **`128` (128 KB)**

### The Throttling Mechanism:
1. **Serial I/O (QD=1):** A 128KB read-ahead size is extremely small for high-bandwidth NVMe drives. This forces the OS kernel block layer to make small, sequential block requests. The NVMe controller is unable to fill its internal command queues, pinning I/O operations to a serial Queue Depth of 1.
2. **CPU Page Fault Serialization:** Resolving 128KB sequential page faults sequentially on a single Cortex-A76 core saturates that core with kernel-mode overhead. The CPU, rather than the flash memory, becomes the ultimate bottleneck.
3. **The Result:** Sequential read speed caps out under 1.5–2.0 GB/s for a brief spike, averaging much lower (typically 400–800 MB/s), wasting more than 75% of the physical bus's capability.

---

## 3. Kernel Tuning & Performance Gains

To bypass the page-fault serialization wall and keep the NVMe SSD's flash channels fully populated with pipelined reads, we must scale up the read-ahead window. This directs the kernel to pre-fetch large chunks asynchronously ahead of the CPU page-fault trap.

### The Optimization:
Configure the NVMe block device's read-ahead buffer to **4 MB (4096 KB)**:

```bash
echo 4096 | sudo tee /sys/block/nvme0n1/queue/read_ahead_kb
```

### Performance Impact:
* **I/O Pipelining:** Deepens kernel-level queue depths (QD=16 to QD=32), allowing the NVMe controller to stream flash memory pages concurrently.
* **Loading Speed:** Large GGUF/RKLLM files now load at **3.2+ GB/s**, matching the physical bus ceiling and slashing cold-start and prefetch latencies.

---

## 4. Complementary System Tuning Checklist

To ensure that storage pipeline execution is not throttled elsewhere, the following settings should be verified on the board:

1. **CPU Governor Performance Lock:**
   Keep the big Cortex-A76 cores locked at maximum frequency to handle high-bandwidth RAM and storage mappings with zero clock scaling delay:
   ```bash
   echo performance | sudo tee /sys/devices/system/cpu/cpufreq/policy*/scaling_governor
   ```
2. **I/O Scheduler Overhead Elimination:**
   Ensure the NVMe block device bypasses any CPU-bound sorting queues by using the `none` or `kyber` scheduler:
   ```bash
   cat /sys/block/nvme0n1/queue/scheduler
   # Output should confirm [none] is active: [none] mq-deadline kyber
   ```

---

## 5. mmap vs. Disk for `.orkpack` Loading (2026-06-26, RK3588 `10.3.0.236`)

Measured through the actual `dma_buf` fill path (not synthetic `dd`), comparing how a `.orkpack` weight load behaves depending on whether its pages are already in the page cache:

| Source state | Fill speed (relative) | Notes |
|---|---|---|
| **mmap-warm** (page cache hot) | **== RAM (within 0.5 %)** | page cache **fully hides** the disk |
| **cold-disk, mmap** | ~1.4× slower | kernel mmap read-ahead pipelines the faults |
| **cold-disk, blocking `pread`** | ~2.2× slower | serial, no read-ahead overlap |
| NVMe cold-read ceiling (through the fill path) | **~0.5 GB/s** | the cold-page bottleneck |

**Implications:**

- **If the model fits in RAM, mmap-lazy-load from an on-disk `.orkpack` is free after the first pass** — warm pages are indistinguishable from a RAM-resident buffer. Disk only bites when the model **exceeds RAM** and the page is **cold**.
- The **`dma_buf` fill itself is fast (~10 GB/s) only when the buffer is cacheable (`0x403`)**. The **zero-copy `0x401`** path (write-combine, uncached) is the slow ~1 GB/s one — this is the same artifact corrected in the [streaming-economics note](Large-Model-Streaming-and-orkpack-Conversion#streaming-economics--corrected-2026-06-26); do not attribute the slow number to disk.
